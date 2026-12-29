"""
In-processing fairness mitigation: adversarial debiasing for FT-Transformer
via a gradient reversal layer (GRL).

Architecture
------------
- Main branch : FTTransformerBinary → scalar logit → BCEWithLogitsLoss
- Adversary   : GRL(CLS embedding) → 2-layer MLP → CrossEntropyLoss(Gender)

The GRL negates the adversary gradient as it flows back through the encoder,
forcing the CLS representation to be uninformative about the sensitive attribute
while remaining useful for the main prediction task.

Sensitive feature : Gender (binary: Female=1, Male=0)
Lambda (GRL)      : fixed at ADV_LAMBDA (default 1.0)
Early stopping    : patience on validation main-task loss

Outputs: data/ctrl_outputs_mitigated/in/adversarial_debiasing/fttransformer/
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_HERE        = Path(__file__).resolve().parent
_SCRIPTS_DIR = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from mitigation.inproc.config import (  # noqa: E402
    ADV_BATCH_SIZE,
    ADV_D_TOKEN,
    ADV_DROPOUT,
    ADV_EPOCHS,
    ADV_LAMBDA,
    ADV_LR,
    ADV_N_HEADS,
    ADV_N_LAYERS,
    ADV_PATIENCE,
    ADV_WEIGHT_DECAY,
    ADV_ADVERSARY_DIM,
    DATA_DIR,
    DATASETS,
    MITIGATED_PRED_ROOT,
)
from models.train_ctrl_fttransformer import (  # noqa: E402
    FTTransformerBinary,
    fit_preprocessors,
    transform_dataframe,
)

METRICS = ["AUROC", "AUPRG", "DRMSCE", "EUR"]
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]

DATASET_CSV = {
    "Original":      "Student_Depression_Original_ctrl.csv",
    "latentMDD":     "Student_Depression_latentMDD_ctrl.csv",
    "latentMDD+SES": "Student_Depression_latentMDD_SES_ctrl.csv",
}

NON_FEATURE_COLS     = {"id", "Depression"}
OPTIONAL_INJECT_COLS = {"height_cm", "SES"}


# ---------------------------------------------------------------------------
# Gradient reversal layer
# ---------------------------------------------------------------------------

class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lam: float = 1.0):
        super().__init__()
        self.lam = lam

    def forward(self, x):
        return _GradientReversalFn.apply(x, self.lam)


# ---------------------------------------------------------------------------
# FT-Transformer + adversary head
# ---------------------------------------------------------------------------

class FTTransformerWithAdversary(nn.Module):
    def __init__(
        self,
        base: FTTransformerBinary,
        adversary_dim: int = 64,
        n_sensitive_classes: int = 2,
        lam: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.grl  = GradientReversalLayer(lam)
        self.adv  = nn.Sequential(
            nn.Linear(base.d_token, adversary_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(adversary_dim, n_sensitive_classes),
        )

    def forward(self, x_num, x_cat):
        logit_main = self.base(x_num, x_cat)
        cls_emb    = self.base(x_num, x_cat, return_cls=True)
        logit_adv  = self.adv(self.grl(cls_emb))
        return logit_main, logit_adv


# ---------------------------------------------------------------------------
# Metrics (self-contained to avoid cross-script imports changing under us)
# ---------------------------------------------------------------------------

def _auroc(y_true, y_prob):
    from sklearn.metrics import roc_auc_score
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


def _auprg(y_true, y_prob):
    from sklearn.metrics import precision_recall_curve
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    prevalence = float(np.mean(y_true == 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        pg = (precision[:-1] - prevalence) / ((1 - prevalence) * precision[:-1])
        rg = (recall[:-1] - prevalence) / ((1 - prevalence) * recall[:-1])
    msk = np.isfinite(pg) & np.isfinite(rg) & (rg >= 0) & (rg <= 1)
    if np.sum(msk) < 2:
        return np.nan
    rg, pg = rg[msk], pg[msk]
    order = np.argsort(rg)
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fn(y=pg[order], x=rg[order]))


def _drmsce(y_true, y_prob):
    from models.train_ctrl_lr_xgb import drmsce_score_safe  # type: ignore
    return drmsce_score_safe(y_true, y_prob)


def _eur(y_true, y_prob, mask):
    from models.train_ctrl_lr_xgb import eur_score_safe  # type: ignore
    return eur_score_safe(y_true, y_prob, mask)


def compute_subgroup_metrics(y_true, y_prob, eval_df):
    gender = eval_df["Gender"].values
    ses    = eval_df.get("SES_orig", None)

    subgroups: dict[str, np.ndarray] = {
        "men":   gender == "Male",
        "women": gender == "Female",
    }
    if ses is not None:
        ses_arr = np.asarray(ses)
        for s in range(1, 5):
            subgroups[f"men_SES{s}"]   = (gender == "Male")   & (ses_arr == s)
            subgroups[f"women_SES{s}"] = (gender == "Female") & (ses_arr == s)
    else:
        for s in range(1, 5):
            subgroups[f"men_SES{s}"]   = np.zeros(len(y_true), dtype=bool)
            subgroups[f"women_SES{s}"] = np.zeros(len(y_true), dtype=bool)

    results: dict[str, dict] = {}
    for col, mask in subgroups.items():
        mask = np.asarray(mask, dtype=bool)
        if np.sum(mask) == 0:
            results[col] = {m: np.nan for m in METRICS}
            continue
        yt, yp = y_true[mask], y_prob[mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[col] = {
                "AUROC":  _auroc(yt, yp),
                "AUPRG":  _auprg(yt, yp),
                "DRMSCE": _drmsce(yt, yp),
                "EUR":    _eur(y_true, y_prob, mask),
            }
    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split(df: pd.DataFrame, seed: int):
    y             = df["Depression"].astype(int)
    gender_series = df["Gender"].copy()
    ses_series    = df["SES"].copy() if "SES" in df.columns else None

    drop_cols = set(NON_FEATURE_COLS)
    for col in OPTIONAL_INJECT_COLS:
        if col not in df.columns or df[col].isna().all():
            drop_cols.add(col)
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    strat_key = gender_series.astype(str) + "_" + y.astype(str)
    if ses_series is not None:
        strat_key = strat_key + "_" + ses_series.fillna(-1).astype(int).astype(str)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            feature_df, y, test_size=0.2, random_state=seed, stratify=strat_key,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            feature_df, y, test_size=0.2, random_state=seed, stratify=y,
        )

    return X_train, X_test, y_train, y_test, gender_series, ses_series, feature_df


def _make_loader(x_num, x_cat, y_main, y_adv, batch_size, shuffle):
    ds = TensorDataset(
        torch.from_numpy(x_num),
        torch.from_numpy(x_cat),
        torch.from_numpy(y_main.astype(np.float32)),
        torch.from_numpy(y_adv.astype(np.int64)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _train_epoch(model, loader, device, optimizer, crit_main, crit_adv, lam):
    model.train()
    losses = []
    for x_num, x_cat, y_m, y_a in loader:
        x_num, x_cat = x_num.to(device), x_cat.to(device)
        y_m, y_a     = y_m.to(device), y_a.to(device)
        optimizer.zero_grad()
        lg_main, lg_adv = model(x_num, x_cat)
        loss = crit_main(lg_main, y_m) + lam * crit_adv(lg_adv, y_a)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else np.nan


def _val_loss(model, loader, device, crit_main):
    model.eval()
    losses = []
    with torch.no_grad():
        for x_num, x_cat, y_m, _ in loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            y_m          = y_m.to(device)
            lg_main, _   = model(x_num, x_cat)
            losses.append(float(crit_main(lg_main, y_m).detach().cpu()))
    return float(np.mean(losses)) if losses else np.nan


def _predict(model, x_num, x_cat, device, batch_size):
    model.eval()
    ds     = TensorDataset(torch.from_numpy(x_num), torch.from_numpy(x_cat))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs  = []
    with torch.no_grad():
        for x_n, x_c in loader:
            lg, _ = model(x_n.to(device), x_c.to(device))
            probs.append(torch.sigmoid(lg).cpu().numpy())
    return np.concatenate(probs)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(dataset: str, seed: int = 42, epochs: int | None = None) -> None:
    print(f"  [adversarial_debiasing] fttransformer / {dataset}")
    if epochs is None:
        epochs = ADV_EPOCHS

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv_path = DATA_DIR / DATASET_CSV[dataset]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df["Depression"] = df["Depression"].astype(int)

    X_train, X_test, y_train, y_test, gender_series, ses_series, feature_df = _split(df, seed)

    # Val split from training set
    val_strat = y_train if y_train.nunique() > 1 and len(y_train) >= 10 else None
    try:
        X_sub, X_val, y_sub, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=seed, stratify=val_strat,
        )
    except ValueError:
        X_sub, X_val, y_sub, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=seed,
        )

    # Feature typing
    cat_cols = feature_df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    n_med, n_mean, n_std, cat_maps = fit_preprocessors(X_sub, num_cols, cat_cols)

    def _transform(df_part):
        return transform_dataframe(df_part, num_cols, cat_cols, n_med, n_mean, n_std, cat_maps)

    x_sub_num,  x_sub_cat  = _transform(X_sub)
    x_val_num,  x_val_cat  = _transform(X_val)
    x_test_num, x_test_cat = _transform(X_test)

    # Sensitive attribute: Female=1, Male=0
    def _gender(idx):
        return (gender_series.loc[idx] == "Female").astype(int).values

    y_sub_m  = y_sub.values.astype(int)
    y_val_m  = y_val.values.astype(int)
    y_test_m = y_test.values.astype(int)

    train_loader = _make_loader(x_sub_num, x_sub_cat, y_sub_m,  _gender(X_sub.index),  ADV_BATCH_SIZE, shuffle=True)
    val_loader   = _make_loader(x_val_num, x_val_cat, y_val_m,  _gender(X_val.index),  ADV_BATCH_SIZE, shuffle=False)

    cat_cardinalities = [len(cat_maps[c]) for c in cat_cols]
    base = FTTransformerBinary(
        n_num_features=len(num_cols),
        cat_cardinalities=cat_cardinalities,
        d_token=ADV_D_TOKEN,
        n_layers=ADV_N_LAYERS,
        n_heads=ADV_N_HEADS,
        dropout=ADV_DROPOUT,
    )
    model = FTTransformerWithAdversary(
        base,
        adversary_dim=ADV_ADVERSARY_DIM,
        n_sensitive_classes=2,
        lam=ADV_LAMBDA,
    ).to(device)

    optimizer  = torch.optim.AdamW(model.parameters(), lr=ADV_LR, weight_decay=ADV_WEIGHT_DECAY)
    crit_main  = nn.BCEWithLogitsLoss()
    crit_adv   = nn.CrossEntropyLoss()

    best_val   = float("inf")
    best_state = None
    patience   = 0

    for epoch in range(epochs):
        _train_epoch(model, train_loader, device, optimizer, crit_main, crit_adv, ADV_LAMBDA)
        val = _val_loss(model, val_loader, device, crit_main)
        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  val_loss={val:.4f}")
        if val < best_val:
            best_val   = val
            best_state = copy.deepcopy(model.state_dict())
            patience   = 0
        else:
            patience += 1
            if patience >= ADV_PATIENCE:
                print(f"    early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_prob = _predict(model, x_test_num, x_test_cat, device, ADV_BATCH_SIZE)

    # Assemble evaluation metadata
    test_idx  = X_test.index
    eval_meta = pd.DataFrame({"Gender": gender_series.loc[test_idx].values}, index=test_idx)
    if ses_series is not None:
        eval_meta["SES_orig"] = pd.to_numeric(ses_series.loc[test_idx], errors="coerce").values

    # Save outputs
    out_dir = MITIGATED_PRED_ROOT / "in" / "adversarial_debiasing" / "fttransformer"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = eval_meta.copy()
    pred_df["y_true"] = y_test_m
    pred_df["y_prob"] = y_prob
    pred_df.to_csv(
        out_dir / f"{dataset}_fttransformer_adversarial_debiasing_predictions.csv",
        index=False,
    )

    sg = compute_subgroup_metrics(y_test_m, y_prob, eval_meta)
    for metric in METRICS:
        rows = {col: sg.get(col, {}).get(metric, np.nan) for col in COL_ORDER}
        pd.DataFrame([rows]).to_csv(out_dir / f"table_{metric}.csv", index=False)

    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(
        description="In-processing: adversarial debiasing for FT-Transformer (GRL)"
    )
    p.add_argument("--dataset", choices=list(DATASET_CSV), default="Original")
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--epochs",  type=int, default=None)
    args = p.parse_args()
    run(args.dataset, seed=args.seed, epochs=args.epochs)


if __name__ == "__main__":
    main()

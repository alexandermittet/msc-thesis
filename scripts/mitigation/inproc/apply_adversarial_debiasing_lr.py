"""
In-processing fairness mitigation: adversarial debiasing for Logistic Regression
via a gradient reversal layer (GRL) — Zhang et al. (2018).

Architecture
------------
- Main branch : nn.Linear(n_features, 1) → scalar logit → BCEWithLogitsLoss
  (single linear layer, equivalent to logistic regression)
- Adversary   : GRL(logit) → 2-layer MLP → CrossEntropyLoss(Gender)

The GRL negates the adversary gradient as it flows back through the linear layer,
forcing the weights to produce scores that are uninformative about the sensitive
attribute while remaining useful for the main prediction task.

Sensitive feature : Gender (binary: Female=1, Male=0)
Lambda (GRL)      : fixed at ADV_LAMBDA (default 1.0)
Early stopping    : patience on validation main-task loss

Reference: Zhang et al. (2018), "Mitigating Unwanted Biases with Adversarial Learning"

Outputs: data/ctrl_outputs_mitigated/in/adversarial_debiasing_lr/lr/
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
    ADV_ADVERSARY_DIM,
    ADV_BATCH_SIZE,
    ADV_DROPOUT,
    ADV_EPOCHS,
    ADV_LAMBDA,
    ADV_LR,
    ADV_PATIENCE,
    ADV_WEIGHT_DECAY,
    DATA_DIR,
    DATASETS,
    MITIGATED_PRED_ROOT,
)
from models.train_ctrl_lr_xgb import (  # noqa: E402
    build_preprocessor,
    compute_subgroup_metrics,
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
# Linear main branch + adversary head
# ---------------------------------------------------------------------------

class LinearWithAdversary(nn.Module):
    """Single-layer logistic regression backbone with GRL adversary."""

    def __init__(
        self,
        n_features: int,
        adversary_dim: int = 64,
        n_sensitive_classes: int = 2,
        lam: float = 1.0,
    ):
        super().__init__()
        self.main = nn.Linear(n_features, 1)
        self.grl  = GradientReversalLayer(lam)
        self.adv  = nn.Sequential(
            nn.Linear(1, adversary_dim),
            nn.ReLU(),
            nn.Dropout(ADV_DROPOUT),
            nn.Linear(adversary_dim, n_sensitive_classes),
        )

    def forward(self, x: torch.Tensor):
        logit     = self.main(x).squeeze(-1)              # (B,)
        logit_adv = self.adv(self.grl(logit.unsqueeze(-1)))  # (B, 2)
        return logit, logit_adv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_dataset(dataset_label: str) -> pd.DataFrame:
    csv_path = DATA_DIR / DATASET_CSV[dataset_label]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df["Depression"] = df["Depression"].astype(int)
    return df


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

    return X_train, X_test, y_train, y_test, gender_series, ses_series


def _to_dense(preprocessor, X):
    import scipy.sparse as sp
    result = preprocessor.transform(X)
    return result.toarray() if sp.issparse(result) else np.asarray(result)


def _make_loader(x, y_main, y_adv, batch_size, shuffle):
    ds = TensorDataset(
        torch.from_numpy(x.astype(np.float32)),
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
    for x, y_m, y_a in loader:
        x, y_m, y_a = x.to(device), y_m.to(device), y_a.to(device)
        optimizer.zero_grad()
        lg_main, lg_adv = model(x)
        loss = crit_main(lg_main, y_m) + lam * crit_adv(lg_adv, y_a)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else np.nan


def _val_loss(model, loader, device, crit_main):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y_m, _ in loader:
            x, y_m = x.to(device), y_m.to(device)
            lg_main, _ = model(x)
            losses.append(float(crit_main(lg_main, y_m).detach().cpu()))
    return float(np.mean(losses)) if losses else np.nan


def _predict(model, x_np, device, batch_size):
    model.eval()
    ds     = TensorDataset(torch.from_numpy(x_np.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs  = []
    with torch.no_grad():
        for (x,) in loader:
            lg, _ = model(x.to(device))
            probs.append(torch.sigmoid(lg).cpu().numpy())
    return np.concatenate(probs)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(dataset: str, seed: int = 42, epochs: int | None = None) -> None:
    print(f"  [adversarial_debiasing_lr] lr / {dataset}")
    if epochs is None:
        epochs = ADV_EPOCHS

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = _load_dataset(dataset)
    X_train, X_test, y_train, y_test, gender_series, ses_series = _split(df, seed)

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

    preprocessor = build_preprocessor(X_sub)
    preprocessor.fit(X_sub)

    x_sub  = _to_dense(preprocessor, X_sub).astype(np.float32)
    x_val  = _to_dense(preprocessor, X_val).astype(np.float32)
    x_test = _to_dense(preprocessor, X_test).astype(np.float32)

    def _gender_arr(idx):
        return (gender_series.loc[idx].values == "Female").astype(int)

    y_sub_m  = y_sub.values.astype(int)
    y_val_m  = y_val.values.astype(int)
    y_test_m = y_test.values.astype(int)

    train_loader = _make_loader(x_sub,  y_sub_m, _gender_arr(X_sub.index),  ADV_BATCH_SIZE, shuffle=True)
    val_loader   = _make_loader(x_val,  y_val_m, _gender_arr(X_val.index),  ADV_BATCH_SIZE, shuffle=False)

    n_features = x_sub.shape[1]
    model = LinearWithAdversary(
        n_features=n_features,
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

    y_prob = _predict(model, x_test, device, ADV_BATCH_SIZE)

    # Evaluation metadata
    test_idx  = X_test.index
    eval_meta = pd.DataFrame({"Gender": gender_series.loc[test_idx].values}, index=test_idx)
    if ses_series is not None:
        eval_meta["SES_orig"] = pd.to_numeric(ses_series.loc[test_idx], errors="coerce").values

    # Save outputs
    out_dir = MITIGATED_PRED_ROOT / "in" / "adversarial_debiasing_lr" / "lr"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = eval_meta.copy()
    pred_df["y_true"] = y_test_m
    pred_df["y_prob"] = y_prob
    pred_df.to_csv(
        out_dir / f"{dataset}_lr_adversarial_debiasing_lr_predictions.csv",
        index=False,
    )

    sg = compute_subgroup_metrics(y_test_m, y_prob, eval_meta)
    for metric in METRICS:
        rows = {col: sg.get(col, {}).get(metric, np.nan) for col in COL_ORDER}
        pd.DataFrame([rows]).to_csv(out_dir / f"table_{metric}.csv", index=False)

    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(
        description="In-processing: adversarial debiasing for LR (Zhang et al. 2018)"
    )
    p.add_argument("--model",   choices=["lr"], default="lr")
    p.add_argument("--dataset", choices=list(DATASET_CSV), default="Original")
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--epochs",  type=int, default=None)
    args = p.parse_args()
    run(args.dataset, seed=args.seed, epochs=args.epochs)


if __name__ == "__main__":
    main()

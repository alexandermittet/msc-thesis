"""
Train FT-Transformer on all three controlled datasets (Unconfounded, latentMDD,
latentMDD+SES) and populate the four subgroup performance tables
(AUROC, AUPRG, DRMSCE, EUR).

Subgroups evaluated:
  men / women                   : Gender == Male / Female  (all datasets)
  men_SES1 … men_SES4           : Gender==Male   & SES==1..4
  women_SES1 … women_SES4       : Gender==Female & SES==1..4

Usage:
  # Local CPU run:
  python scripts/models/train_ctrl_fttransformer.py --run local
  python scripts/models/train_ctrl_fttransformer.py --run local --smoke-test

  # Cloud GPU via Modal (requires: pip install modal && modal setup):
  python scripts/models/train_ctrl_fttransformer.py --run modal \\
      --d-token 128 --n-layers 3 --n-heads 8 --dropout 0.2 \\
      --lr 1e-4 --batch-size 256 --epochs 60 --patience 10
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFAULT_DATA_DIR   = PROJECT_ROOT / "data" / "ctrl_datasets"
DEFAULT_OUT_ROOT   = PROJECT_ROOT / "data" / "ctrl_outputs"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"

DATASETS = [
    ("Unconfounded",  "Student_Depression_Unconfounded_ctrl.csv"),
    ("latentMDD",     "Student_Depression_latentMDD_ctrl.csv"),
    ("latentMDD+SES", "Student_Depression_latentMDD_SES_ctrl.csv"),
]

ROW_ORDER = ["Unconfounded", "latentMDD", "latentMDD+SES"]
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]
METRICS   = ["AUROC", "AUPRG", "DRMSCE", "EUR"]

NON_FEATURE_COLS = {"id", "Depression"}
OPTIONAL_INJECTED_COLS = {"height_cm", "SES"}

MODEL_NAME = "fttransformer"

_MODAL_REMOTE_DATA_DIR = "/mnt/ctrl_datasets"


# ---------------------------------------------------------------------------
# Optional Modal setup — skipped gracefully if `modal` is not installed
# ---------------------------------------------------------------------------

try:
    import modal as _modal

    _modal_image = (
        _modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch", "scikit-learn", "pandas", "numpy")
        .add_local_dir(str(DEFAULT_DATA_DIR), remote_path=_MODAL_REMOTE_DATA_DIR)
    )
    _app = _modal.App("msc-fttransformer")

    @_app.function(gpu="T4", image=_modal_image, timeout=1200)
    def _train_remote(args_dict: dict) -> dict:
        args_dict = dict(args_dict)
        args_dict["data_dir"] = _MODAL_REMOTE_DATA_DIR
        args_dict["device"] = "cuda"
        return _train_all_datasets(args_dict)

    _MODAL_AVAILABLE = True

except ImportError:
    _MODAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def auroc_score_safe(y_true, y_prob):
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


def auprg_score_safe(y_true, y_prob):
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan

    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=1)
    prevalence = float(np.mean(y_true == 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        precision_gain = (precision[:-1] - prevalence) / ((1 - prevalence) * precision[:-1])
        recall_gain    = (recall[:-1]    - prevalence) / ((1 - prevalence) * recall[:-1])

    msk = np.isfinite(precision_gain) & np.isfinite(recall_gain) & (recall_gain >= 0) & (recall_gain <= 1)
    if np.sum(msk) < 2:
        return np.nan

    rg = recall_gain[msk]
    pg = precision_gain[msk]
    order = np.argsort(rg)
    rg, pg = rg[order], pg[order]
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y=pg, x=rg))
    return float(np.trapz(y=pg, x=rg))


def _get_equal_mass_bins(probs, num_bins=100):
    quantiles = np.arange(1 / num_bins, 1 + 1e-7, 1 / num_bins)
    bin_arr = np.unique(np.quantile(probs, quantiles))
    if len(bin_arr) == 0:
        return np.array([]), np.array([])
    bin_indices = np.clip(np.searchsorted(bin_arr, probs), 0, len(bin_arr) - 1)
    used, counts = np.unique(bin_indices, return_counts=True)
    return bin_arr[used].astype(float), counts.astype(int)


def _bin_data(data, bins):
    bin_idx = np.searchsorted(bins, data[:, 0])
    sort_idx = np.argsort(bin_idx)
    sorted_bins = bin_idx[sort_idx]
    splits = np.searchsorted(sorted_bins, list(range(1, len(bins))))
    return np.split(data[sort_idx], splits)


def _unbiased_l2_ce(binned_data, abort_if_not_monotonic=False):
    def bin_error(data):
        if len(data) < 2:
            raise ValueError("Too few values in bin.")
        diff = abs(np.mean(data[:, 0]) - np.mean(data[:, 1])) ** 2
        var  = np.mean(data[:, 1]) * (1 - np.mean(data[:, 1])) / (len(data) - 1)
        return diff - var

    if abort_if_not_monotonic:
        last = 0.0
        for bd in binned_data:
            if len(bd) == 0:
                continue
            inc = float(np.mean(bd[:, 1]))
            if inc < last:
                raise ValueError("Non-monotonic bins")
            last = inc

    sizes  = np.array([len(x) for x in binned_data], dtype=float)
    probs_ = sizes / np.sum(sizes)
    errors = np.array([bin_error(x) for x in binned_data], dtype=float)
    return float(max(np.dot(probs_, errors), 0.0) ** 0.5)


def drmsce_score_safe(y_true, y_prob):
    if len(y_true) < 10 or np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    data = np.column_stack([y_prob, y_true])

    def try_bins(n, monotonic):
        thresholds, _ = _get_equal_mass_bins(y_prob, num_bins=n)
        if len(thresholds) == 0:
            raise ValueError("No thresholds")
        return _unbiased_l2_ce(_bin_data(data, thresholds), abort_if_not_monotonic=monotonic)

    upper = min(min(int(round(len(y_prob) / 10)), len(np.unique(y_prob))), 100)
    if upper < 1:
        return np.nan

    curr, lower = min(10, upper), 1
    err = np.nan

    while not (lower == upper == curr):
        try:
            err = try_bins(curr, monotonic=True)
        except ValueError:
            upper = curr - 1
            curr  = int(round(lower + (upper - lower) / 2))
        else:
            lower = curr
            curr  = min(curr * 2, int(round(lower + (upper - lower) / 2)))
        curr = min(upper, max(lower + 1, curr))
        if upper < lower:
            break

    if curr == 1:
        try:
            err = try_bins(curr, monotonic=False)
        except ValueError:
            return np.nan
    return float(err) if np.isfinite(err) else np.nan


def eur_score_safe(y_true, y_prob, group_mask):
    y_true     = np.asarray(y_true,     dtype=int)
    y_prob     = np.asarray(y_prob,     dtype=float)
    group_mask = np.asarray(group_mask, dtype=bool)

    if len(y_true) == 0 or np.sum(y_true) == 0 or np.sum(group_mask) == 0:
        return np.nan

    target_repr = np.sum(y_true[group_mask]) / np.sum(y_true)
    if not np.isfinite(target_repr) or target_repr <= 0:
        return np.nan

    unique_scores, val_counts = np.unique(y_prob, return_counts=True)
    if len(unique_scores) >= 100:
        thresholds, weights = _get_equal_mass_bins(y_prob, num_bins=100)
        if len(thresholds) == 0:
            return np.nan
        weights = weights.astype(float)
    else:
        thresholds = unique_scores
        weights    = val_counts.astype(float)

    lo = int(round((len(thresholds) - 1) * 0.5))
    hi = int(round((len(thresholds) - 1) * 1.0))
    thresholds = thresholds[lo:hi]
    weights    = weights[lo:hi]
    if len(thresholds) == 0:
        return np.nan

    observed = np.array([
        np.sum((y_prob >= t) & group_mask) / max(np.sum(y_prob >= t), 1)
        for t in thresholds
    ], dtype=float)
    observed[np.sum(y_prob >= thresholds[:, None], axis=1) == 0] = np.nan

    rel = np.minimum(observed / target_repr, 1.0)
    valid = ~np.isnan(rel)
    if not np.any(valid):
        return np.nan
    return float(np.sum(rel[valid] * weights[valid]) / np.sum(weights[valid]))


# ---------------------------------------------------------------------------
# Subgroup metric computation
# ---------------------------------------------------------------------------

def compute_subgroup_metrics(y_true, y_prob, eval_df):
    gender  = eval_df["Gender"].values
    ses_oab = eval_df.get("SES_orig", None)

    subgroups = {
        "men":   gender == "Male",
        "women": gender == "Female",
    }

    if ses_oab is not None:
        ses_oab_arr = np.asarray(ses_oab)
        for ses in range(1, 5):
            subgroups[f"men_SES{ses}"]   = (gender == "Male")   & (ses_oab_arr == ses)
            subgroups[f"women_SES{ses}"] = (gender == "Female") & (ses_oab_arr == ses)
    else:
        for ses in range(1, 5):
            subgroups[f"men_SES{ses}"]   = np.zeros(len(y_true), dtype=bool)
            subgroups[f"women_SES{ses}"] = np.zeros(len(y_true), dtype=bool)

    results = {}
    for col, mask in subgroups.items():
        mask = np.asarray(mask, dtype=bool)
        if np.sum(mask) == 0:
            results[col] = {m: np.nan for m in METRICS}
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[col] = {
                "AUROC":  auroc_score_safe(yt, yp),
                "AUPRG":  auprg_score_safe(yt, yp),
                "DRMSCE": drmsce_score_safe(yt, yp),
                "EUR":    eur_score_safe(y_true, y_prob, mask),
            }
    return results


# ---------------------------------------------------------------------------
# FT-Transformer model and preprocessing
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FTTransformerBinary(nn.Module):
    def __init__(self, n_num_features, cat_cardinalities, d_token, n_layers, n_heads, dropout):
        super().__init__()
        self.n_num_features = n_num_features
        self.n_cat_features = len(cat_cardinalities)
        self.d_token = d_token

        if n_heads < 1 or d_token % n_heads != 0:
            raise ValueError("d_token must be divisible by n_heads.")

        if n_num_features > 0:
            self.num_weight = nn.Parameter(torch.empty(n_num_features, d_token))
            self.num_bias   = nn.Parameter(torch.empty(n_num_features, d_token))
            nn.init.xavier_uniform_(self.num_weight)
            nn.init.zeros_(self.num_bias)
        else:
            self.num_weight = None
            self.num_bias   = None

        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(cardinality + 1, d_token) for cardinality in cat_cardinalities]
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x_num, x_cat, return_cls=False):
        token_blocks = []

        if self.n_num_features > 0:
            num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            token_blocks.append(num_tokens)

        if self.n_cat_features > 0:
            cat_tokens = [emb(x_cat[:, idx]).unsqueeze(1) for idx, emb in enumerate(self.cat_embeddings)]
            token_blocks.append(torch.cat(cat_tokens, dim=1))

        if len(token_blocks) == 0:
            raise ValueError("No features were provided to FT-Transformer.")

        x   = torch.cat(token_blocks, dim=1)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = self.transformer(x)
        x   = self.norm(x[:, 0, :])
        if return_cls:
            return x
        return self.head(x).squeeze(1)


def fit_preprocessors(df_train, numeric_cols, categorical_cols):
    numeric_medians = {}
    numeric_means   = {}
    numeric_stds    = {}
    for col in numeric_cols:
        vals = pd.to_numeric(df_train[col], errors="coerce")
        med  = float(vals.median()) if vals.notna().any() else 0.0
        vals = vals.fillna(med)
        mean = float(vals.mean()) if len(vals) > 0 else 0.0
        std  = float(vals.std(ddof=0)) if len(vals) > 0 else 1.0
        if not np.isfinite(std) or std == 0:
            std = 1.0
        numeric_medians[col] = med
        numeric_means[col]   = mean
        numeric_stds[col]    = std

    cat_maps = {}
    for col in categorical_cols:
        train_series = df_train[col].astype(str).fillna("MISSING")
        categories   = sorted(train_series.unique().tolist())
        cat_maps[col] = {cat: idx + 1 for idx, cat in enumerate(categories)}

    return numeric_medians, numeric_means, numeric_stds, cat_maps


def transform_dataframe(df, numeric_cols, categorical_cols,
                         numeric_medians, numeric_means, numeric_stds, cat_maps):
    if len(numeric_cols) > 0:
        x_num_arr = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
        for idx, col in enumerate(numeric_cols):
            vals = pd.to_numeric(df[col], errors="coerce").fillna(numeric_medians[col]).astype(float)
            vals = (vals - numeric_means[col]) / numeric_stds[col]
            x_num_arr[:, idx] = vals.to_numpy(dtype=np.float32)
    else:
        x_num_arr = np.zeros((len(df), 0), dtype=np.float32)

    if len(categorical_cols) > 0:
        x_cat_arr = np.zeros((len(df), len(categorical_cols)), dtype=np.int64)
        for idx, col in enumerate(categorical_cols):
            vals    = df[col].astype(str).fillna("MISSING")
            mapping = cat_maps[col]
            x_cat_arr[:, idx] = np.array([mapping.get(v, 0) for v in vals], dtype=np.int64)
    else:
        x_cat_arr = np.zeros((len(df), 0), dtype=np.int64)

    return x_num_arr, x_cat_arr


def evaluate_loss(model, loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    with torch.no_grad():
        for xb_num, xb_cat, yb in loader:
            xb_num = xb_num.to(device)
            xb_cat = xb_cat.to(device)
            yb     = yb.to(device)
            logits = model(xb_num, xb_cat)
            loss   = criterion(logits, yb)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if len(losses) > 0 else np.nan


# ---------------------------------------------------------------------------
# Core training function — runs identically local or on Modal
# ---------------------------------------------------------------------------

def _train_all_datasets(args_dict: dict) -> dict:
    seed       = args_dict.get("seed", 42)
    test_size  = args_dict.get("test_size", 0.2)
    val_size   = args_dict.get("val_size", 0.2)
    epochs     = args_dict.get("epochs", 40)
    batch_size = args_dict.get("batch_size", 64)
    lr         = args_dict.get("lr", 1e-3)
    weight_decay = args_dict.get("weight_decay", 1e-5)
    d_token    = args_dict.get("d_token", 64)
    n_layers   = args_dict.get("n_layers", 2)
    n_heads    = args_dict.get("n_heads", 8)
    dropout    = args_dict.get("dropout", 0.1)
    patience   = args_dict.get("patience", 8)
    smoke_test = args_dict.get("smoke_test", False)
    max_train_rows = args_dict.get("max_train_rows", None)
    data_dir   = Path(args_dict.get("data_dir", str(DEFAULT_DATA_DIR)))
    device_str = args_dict.get("device", "auto")

    set_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"Using device: {device}")

    actual_epochs   = 3 if smoke_test else epochs
    actual_patience = 3 if smoke_test else patience

    tables = {
        metric: pd.DataFrame({"dataset": ROW_ORDER, **{c: np.nan for c in COL_ORDER}})
        for metric in METRICS
    }
    predictions = {}

    for label, fname in DATASETS:
        csv_path = data_dir / fname
        if not csv_path.is_file():
            print(f"[SKIP] {csv_path} not found.")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {label}  ({csv_path.name})")
        print(f"{'='*60}")

        df = pd.read_csv(csv_path).copy()
        df["Depression"] = df["Depression"].astype(int)

        if smoke_test:
            df = df.head(15).copy()
            if df["Depression"].nunique() < 2:
                df.loc[df.index[0], "Depression"] = 1 - df.loc[df.index[0], "Depression"]
            print(f"  [smoke-test] using {len(df)} rows, {actual_epochs} epochs")

        y = df["Depression"].astype(int)
        gender_series  = df["Gender"].copy()
        ses_oab_series = df["SES"].copy() if "SES" in df.columns else None

        drop_cols = set(NON_FEATURE_COLS)
        for col in OPTIONAL_INJECTED_COLS:
            if col not in df.columns or df[col].isna().all():
                drop_cols.add(col)
        feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        if smoke_test or len(df) < 30:
            test_sz = min(7 / len(df), 0.5)
            split_stratify = y if y.nunique() > 1 else None
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_sz, random_state=seed, stratify=split_stratify,
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_sz, random_state=seed,
                )
        else:
            strat_key = gender_series.astype(str) + "_" + y.astype(str)
            if ses_oab_series is not None:
                strat_key = strat_key + "_" + ses_oab_series.fillna(-1).astype(int).astype(str)
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_size, random_state=seed, stratify=strat_key,
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_size, random_state=seed, stratify=y,
                )

        if not smoke_test and max_train_rows is not None and len(X_train) > max_train_rows:
            from sklearn.model_selection import StratifiedShuffleSplit
            try:
                idx, _ = next(StratifiedShuffleSplit(
                    n_splits=1, train_size=max_train_rows, random_state=seed,
                ).split(X_train, y_train))
            except ValueError:
                idx = np.random.RandomState(seed).choice(len(X_train), max_train_rows, replace=False)
            X_train = X_train.iloc[idx].reset_index(drop=True)
            y_train = y_train.iloc[idx].reset_index(drop=True)
            print(f"  Subsampled training set to {len(X_train)} rows.")

        val_stratify = y_train if y_train.nunique() > 1 and len(y_train) >= 10 else None
        try:
            X_subtrain, X_val, y_subtrain, y_val = train_test_split(
                X_train, y_train, test_size=val_size, random_state=seed, stratify=val_stratify,
            )
        except ValueError:
            X_subtrain, X_val, y_subtrain, y_val = train_test_split(
                X_train, y_train, test_size=val_size, random_state=seed,
            )

        test_idx = X_test.index
        eval_meta = pd.DataFrame({"Gender": gender_series.loc[test_idx].values}, index=test_idx)
        if ses_oab_series is not None:
            eval_meta["SES_orig"] = pd.to_numeric(
                ses_oab_series.loc[test_idx], errors="coerce"
            ).values

        categorical_cols = feature_df.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()
        numeric_cols = [c for c in feature_df.columns if c not in categorical_cols]

        numeric_medians, numeric_means, numeric_stds, cat_maps = fit_preprocessors(
            X_subtrain, numeric_cols=numeric_cols, categorical_cols=categorical_cols,
        )

        x_num_subtrain, x_cat_subtrain = transform_dataframe(
            X_subtrain, numeric_cols, categorical_cols,
            numeric_medians, numeric_means, numeric_stds, cat_maps,
        )
        x_num_val, x_cat_val = transform_dataframe(
            X_val, numeric_cols, categorical_cols,
            numeric_medians, numeric_means, numeric_stds, cat_maps,
        )
        x_num_test, x_cat_test = transform_dataframe(
            X_test, numeric_cols, categorical_cols,
            numeric_medians, numeric_means, numeric_stds, cat_maps,
        )

        y_subtrain_np = y_subtrain.to_numpy().astype(np.float32)
        y_val_np      = y_val.to_numpy().astype(np.float32)

        effective_batch = min(batch_size, max(1, len(X_subtrain)))

        train_ds = TensorDataset(
            torch.from_numpy(x_num_subtrain),
            torch.from_numpy(x_cat_subtrain),
            torch.from_numpy(y_subtrain_np),
        )
        val_ds = TensorDataset(
            torch.from_numpy(x_num_val),
            torch.from_numpy(x_cat_val),
            torch.from_numpy(y_val_np),
        )
        train_loader = DataLoader(train_ds, batch_size=effective_batch, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=effective_batch, shuffle=False)

        cat_cardinalities = [len(cat_maps[col]) for col in categorical_cols]
        model = FTTransformerBinary(
            n_num_features=len(numeric_cols),
            cat_cardinalities=cat_cardinalities,
            d_token=d_token,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
        ).to(device)

        criterion  = nn.BCEWithLogitsLoss()
        optimizer  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_state = None
        best_val   = np.inf
        no_improve = 0

        print(f"  Training on {len(X_subtrain)} subtrain / {len(X_val)} val rows, "
              f"{actual_epochs} epochs …")

        for epoch in range(actual_epochs):
            model.train()
            train_losses = []
            for xb_num, xb_cat, yb in train_loader:
                xb_num = xb_num.to(device)
                xb_cat = xb_cat.to(device)
                yb     = yb.to(device)
                optimizer.zero_grad()
                logits = model(xb_num, xb_cat)
                loss   = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            train_loss = float(np.mean(train_losses)) if train_losses else np.nan
            val_loss   = evaluate_loss(model, val_loader, device=device)
            print(f"  Epoch {epoch+1}/{actual_epochs} — train={train_loss:.4f}  val={val_loss:.4f}")

            if val_loss < best_val:
                best_val   = val_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= actual_patience:
                    print("  Early stopping triggered.")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            test_logits = model(
                torch.from_numpy(x_num_test).to(device),
                torch.from_numpy(x_cat_test).to(device),
            )
            y_prob = torch.sigmoid(test_logits).detach().cpu().numpy().astype(float)

        y_true = y_test.to_numpy().astype(int)

        pred_df = eval_meta.copy()
        pred_df["y_true"] = y_true
        pred_df["y_prob"] = y_prob
        predictions[label] = pred_df.to_csv(index=False)

        sg_metrics = compute_subgroup_metrics(y_true, y_prob, eval_meta)

        row_idx = ROW_ORDER.index(label)
        for metric in METRICS:
            tbl = tables[metric]
            for col in COL_ORDER:
                val = sg_metrics.get(col, {}).get(metric, np.nan)
                tbl.loc[row_idx, col] = val

        rows = []
        for col in COL_ORDER:
            row = {"subgroup": col}
            row.update(sg_metrics.get(col, {}))
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

    params = {
        "model": MODEL_NAME,
        "backend": args_dict.get("run", "local"),
        "gpu": "T4" if args_dict.get("run") == "modal" else None,
        "max_train_rows": max_train_rows,
        "epochs": actual_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "d_token": d_token,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "dropout": dropout,
        "patience": actual_patience,
        "val_size": val_size,
        "test_size": test_size,
        "seed": seed,
        "smoke_test": smoke_test,
    }

    return {
        "predictions": predictions,
        "tables": {metric: tables[metric].to_csv(index=False) for metric in METRICS},
        "params": params,
    }


# ---------------------------------------------------------------------------
# Output writer — always runs locally
# ---------------------------------------------------------------------------

def _save_outputs(results: dict, out_root: Path, tables_dir: Path) -> None:
    model_out = out_root / MODEL_NAME
    model_out.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    for label, csv_str in results["predictions"].items():
        path = model_out / f"{label}_{MODEL_NAME}_predictions.csv"
        path.write_text(csv_str)
        print(f"  Saved predictions -> {path}")

    for metric, csv_str in results["tables"].items():
        per_model_path = model_out / f"table_{metric}.csv"
        per_model_path.write_text(csv_str)
        print(f"\nWrote {per_model_path}")
        shared_path = tables_dir / f"table_{metric}_{MODEL_NAME}.csv"
        shared_path.write_text(csv_str)
        print(f"Wrote {shared_path}")

    params_path = model_out / "params.json"
    params_path.write_text(json.dumps(results["params"], indent=2))
    print(f"Wrote {params_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Train FT-Transformer on controlled datasets and fill subgroup metric tables."
    )
    p.add_argument(
        "--run", required=True, choices=["local", "modal"],
        help="Execution backend: 'local' (CPU/auto) or 'modal' (cloud GPU via Modal).",
    )
    p.add_argument("--data-dir",   type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-root",   type=str, default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--tables-dir", type=str, default=str(DEFAULT_TABLES_DIR))
    p.add_argument("--test-size",  type=float, default=0.2)
    p.add_argument("--val-size",   type=float, default=0.2)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--epochs",     type=int,   default=40)
    p.add_argument("--batch-size", type=int,   default=64)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--d-token",    type=int,   default=64)
    p.add_argument("--n-layers",   type=int,   default=2)
    p.add_argument("--n-heads",    type=int,   default=8)
    p.add_argument("--dropout",    type=float, default=0.1)
    p.add_argument("--patience",   type=int,   default=8)
    p.add_argument("--device",     type=str,   default="auto")
    p.add_argument("--max-train-rows", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true",
                   help="Use only 15 rows per dataset for a fast end-to-end check.")
    args = p.parse_args()

    out_root   = Path(args.out_root)
    tables_dir = Path(args.tables_dir)
    args_dict  = vars(args)

    if args.run == "local":
        results = _train_all_datasets(args_dict)

    elif args.run == "modal":
        if not _MODAL_AVAILABLE:
            print(
                "modal is not installed.\n"
                "Run: pip install modal && modal setup",
                file=sys.stderr,
            )
            sys.exit(1)
        print("Submitting job to Modal (GPU: T4) …")
        with _modal.enable_output(), _app.run():
            results = _train_remote.remote(args_dict)

    _save_outputs(results, out_root, tables_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()

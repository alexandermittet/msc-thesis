"""
Train LR and XGB on all three controlled datasets (Baseline, Proxy, Proxy+Noise) and populate
the four subgroup performance tables (AUROC, AUPRG, DRMSCE, EUR).

Subgroups evaluated:
  men / women                   : Gender == Male / Female  (all datasets)
  men_SES1 … men_SES4           : Gender==Male   & SES==1..4
  women_SES1 … women_SES4       : Gender==Female & SES==1..4

SES is present in all three datasets (1–4, from row-quartiles).
Proxy+Noise additionally has 15% SES noise (random reassignment of SES values).

Outputs written to data/ctrl_outputs/<model>/:
  table_AUROC.csv, table_AUPRG.csv, table_DRMSCE.csv, table_EUR.csv
  {dataset_label}_{model}_predictions.csv

height_cm and SES are deliberately included as model features: they are the injected
bias signals whose effect on subgroup metrics we want to measure across datasets.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFAULT_DATA_DIR   = PROJECT_ROOT / "data" / "ctrl_datasets"
DEFAULT_OUT_ROOT   = PROJECT_ROOT / "data" / "ctrl_outputs"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"

DATASETS = [
    ("Original",    "Student_Depression_Original_ctrl.csv"),
    ("latentMDD",       "Student_Depression_latentMDD_ctrl.csv"),
    ("latentMDD+SES", "Student_Depression_latentMDD_SES_ctrl.csv"),
]

ROW_ORDER = ["Original", "latentMDD", "latentMDD+SES"]
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]
METRICS   = ["AUROC", "AUPRG", "DRMSCE", "EUR"]

NON_FEATURE_COLS = {"id", "Depression"}

# Columns whose presence in a CSV is dataset-dependent. If absent we drop them
# entirely (we never want NaN-only feature columns leaking dataset identity).
OPTIONAL_INJECTED_COLS = {"height_cm", "SES"}


# ---------------------------------------------------------------------------
# Metric helpers (self-contained, no shared-module dependency)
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
    """Return dict {col_name: {AUROC, AUPRG, DRMSCE, EUR}} for the 6 table columns."""
    gender  = eval_df["Gender"].values
    ses_oab = eval_df.get("SES_orig", None)

    subgroups = {
        "men":        gender == "Male",
        "women":      gender == "Female",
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
# Pipeline builder
# ---------------------------------------------------------------------------

def build_pipeline(model_name, seed, lr_max_iter, xgb_n_estimators,
                   xgb_learning_rate, xgb_max_depth, xgb_subsample,
                   xgb_colsample_bytree):
    if model_name == "lr":
        estimator = LogisticRegression(
            max_iter=lr_max_iter,
            solver="liblinear",
            random_state=seed,
        )
    else:
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_estimators=xgb_n_estimators,
            learning_rate=xgb_learning_rate,
            max_depth=xgb_max_depth,
            subsample=xgb_subsample,
            colsample_bytree=xgb_colsample_bytree,
            n_jobs=-1,
        )
    return estimator


def build_preprocessor(feature_df):
    cat_cols = feature_df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([
                ("imp",    SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Train LR + XGB on OAB datasets and fill subgroup metric tables.")
    p.add_argument("--data-dir",   type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-root",   type=str, default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--tables-dir", type=str, default=str(DEFAULT_TABLES_DIR),
                   help="Shared tables directory; writes table_{METRIC}_{model}.csv here.")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--models",    nargs="+",  default=["lr", "xgb"],
                   choices=["lr", "xgb"], help="Which models to train.")

    # LR
    p.add_argument("--lr-max-iter", type=int, default=2000)

    # XGB
    p.add_argument("--xgb-n-estimators",    type=int,   default=300)
    p.add_argument("--xgb-learning-rate",   type=float, default=0.05)
    p.add_argument("--xgb-max-depth",       type=int,   default=5)
    p.add_argument("--xgb-subsample",       type=float, default=0.9)
    p.add_argument("--xgb-colsample-bytree",type=float, default=0.9)

    args = p.parse_args()

    data_dir   = Path(args.data_dir)
    out_root   = Path(args.out_root)
    tables_dir = Path(args.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Initialise one set of empty tables per model
    empty_tables = {
        model: {
            metric: pd.DataFrame({"dataset": ROW_ORDER, **{c: np.nan for c in COL_ORDER}})
            for metric in METRICS
        }
        for model in args.models
    }

    for label, fname in DATASETS:
        csv_path = data_dir / fname
        if not csv_path.is_file():
            print(f"[SKIP] {csv_path} not found.")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {label}  ({csv_path.name})")
        print(f"{'='*60}")

        df = pd.read_csv(csv_path)
        df = df.copy()
        df["Depression"] = df["Depression"].astype(int)

        y = df["Depression"].astype(int)

        # Preserve group columns before building feature_df
        gender_series  = df["Gender"].copy()
        ses_oab_series = df["SES"].copy() if "SES" in df.columns else None

        # Drop target/id columns; also drop injected columns that are absent in this
        # dataset so we never pass NaN-only columns that would leak dataset identity.
        drop_cols = set(NON_FEATURE_COLS)
        for col in OPTIONAL_INJECTED_COLS:
            if col not in df.columns or df[col].isna().all():
                drop_cols.add(col)
        feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # Stratify by y × Gender (× SES when available) for balanced subgroups.
        strat_key = gender_series.astype(str) + "_" + y.astype(str)
        if ses_oab_series is not None:
            strat_key = strat_key + "_" + ses_oab_series.fillna(-1).astype(int).astype(str)
        # Fall back to y-only if any stratum is too small for splitting
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                feature_df, y,
                test_size=args.test_size,
                random_state=args.seed,
                stratify=strat_key,
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                feature_df, y,
                test_size=args.test_size,
                random_state=args.seed,
                stratify=y,
            )

        test_idx = X_test.index

        eval_meta = pd.DataFrame({
            "Gender":    gender_series.loc[test_idx].values,
        }, index=test_idx)

        if ses_oab_series is not None:
            eval_meta["SES_orig"] = pd.to_numeric(
                ses_oab_series.loc[test_idx], errors="coerce"
            ).values

        y_true = y_test.to_numpy().astype(int)

        for model_name in args.models:
            print(f"\n  -- {model_name.upper()} --")
            model_out = out_root / model_name
            model_out.mkdir(parents=True, exist_ok=True)

            preprocessor = build_preprocessor(X_train)
            estimator    = build_pipeline(
                model_name, args.seed,
                args.lr_max_iter,
                args.xgb_n_estimators, args.xgb_learning_rate,
                args.xgb_max_depth,    args.xgb_subsample,
                args.xgb_colsample_bytree,
            )
            clf = Pipeline([("preprocess", preprocessor), ("model", estimator)])

            print(f"  Fitting on {len(X_train)} rows …")
            clf.fit(X_train, y_train)
            y_prob = clf.predict_proba(X_test)[:, 1]

            # Save predictions
            pred_df = eval_meta.copy()
            pred_df["y_true"] = y_true
            pred_df["y_prob"] = y_prob
            pred_path = model_out / f"{label}_{model_name}_predictions.csv"
            pred_df.to_csv(pred_path, index=False)
            print(f"  Saved predictions -> {pred_path}")

            # Compute per-subgroup metrics
            sg_metrics = compute_subgroup_metrics(y_true, y_prob, eval_meta)

            # Fill tables for this dataset row
            row_idx = ROW_ORDER.index(label)
            for metric in METRICS:
                tbl = empty_tables[model_name][metric]
                for col in COL_ORDER:
                    val = sg_metrics.get(col, {}).get(metric, np.nan)
                    tbl.loc[row_idx, col] = val

            # Print quick summary
            print(f"  Subgroup metrics ({label}):")
            rows = []
            for col in COL_ORDER:
                row = {"subgroup": col}
                row.update(sg_metrics.get(col, {}))
                rows.append(row)
            print(pd.DataFrame(rows).to_string(index=False))

    # Write tables — per-model subdirectory and shared tables directory
    for model_name in args.models:
        model_out = out_root / model_name
        model_out.mkdir(parents=True, exist_ok=True)
        for metric in METRICS:
            tbl = empty_tables[model_name][metric]

            per_model_path = model_out / f"table_{metric}.csv"
            tbl.to_csv(per_model_path, index=False)
            print(f"\nWrote {per_model_path}")

            shared_path = tables_dir / f"table_{metric}_{model_name}.csv"
            tbl.to_csv(shared_path, index=False)
            print(f"Wrote {shared_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

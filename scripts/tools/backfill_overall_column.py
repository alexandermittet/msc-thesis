"""
Backfill an 'overall' column (full test-set, no subgroup filter) into all
table_{METRIC}_{model}.csv files in data/ctrl_outputs/tables/ and the
per-model copies in data/ctrl_outputs/{model}/table_{METRIC}.csv.

The 'overall' column is prepended before 'men'.

Usage:
  uv run python scripts/tools/backfill_overall_column.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score


SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PRED_ROOT    = PROJECT_ROOT / "data" / "ctrl_outputs"
TABLES_DIR   = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"

METRICS = ["AUROC", "AUPRG", "DRMSCE", "EUR"]

# Each entry: (pred_csv_stem, table_row_label)
MODEL_DATASETS: dict[str, list[tuple[str, str]]] = {
    "lr": [
        ("Original_lr",       "Original"),
        ("latentMDD_lr",      "latentMDD"),
        ("latentMDD+SES_lr",  "latentMDD+SES"),
    ],
    "xgb": [
        ("Original_xgb",       "Original"),
        ("latentMDD_xgb",      "latentMDD"),
        ("latentMDD+SES_xgb",  "latentMDD+SES"),
    ],
    "tabpfn": [
        ("Unconfounded_tabpfn",  "Unconfounded"),
        ("latentMDD_tabpfn",     "latentMDD"),
        ("latentMDD+SES_tabpfn", "latentMDD+SES"),
    ],
    "fttransformer": [
        ("Unconfounded_fttransformer",  "Unconfounded"),
        ("latentMDD_fttransformer",     "latentMDD"),
        ("latentMDD+SES_fttransformer", "latentMDD+SES"),
    ],
}


# ── metric helpers (self-contained) ───────────────────────────────────────────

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
    msk = (
        np.isfinite(precision_gain) & np.isfinite(recall_gain)
        & (recall_gain >= 0) & (recall_gain <= 1)
    )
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
    bin_idx  = np.searchsorted(bins, data[:, 0])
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


# ── core logic ─────────────────────────────────────────────────────────────────

def compute_overall(pred_csv: Path) -> dict[str, float]:
    df = pd.read_csv(pred_csv)
    y_true = df["y_true"].values.astype(int)
    y_prob = df["y_prob"].values.astype(float)
    mask   = np.ones(len(y_true), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "AUROC":  auroc_score_safe(y_true, y_prob),
            "AUPRG":  auprg_score_safe(y_true, y_prob),
            "DRMSCE": drmsce_score_safe(y_true, y_prob),
            "EUR":    eur_score_safe(y_true, y_prob, mask),
        }


def prepend_overall_column(csv_path: Path, overall_by_row: dict[str, dict[str, float]]) -> None:
    """Insert 'overall' as the first data column in a table CSV, updating if already present."""
    df = pd.read_csv(csv_path, index_col=0)

    # Determine metric from filename: table_AUROC_lr.csv → "AUROC"
    metric = csv_path.stem.split("_")[1]

    overall_col = pd.Series(
        {row: overall_by_row.get(row, {}).get(metric, np.nan) for row in df.index},
        name="overall",
    )

    if "overall" in df.columns:
        df = df.drop(columns=["overall"])
    df.insert(0, "overall", overall_col)
    df.to_csv(csv_path)
    print(f"  Updated → {csv_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    for model, dataset_list in MODEL_DATASETS.items():
        print(f"\n{'='*50}")
        print(f"Model: {model}")
        print(f"{'='*50}")

        overall_by_row: dict[str, dict[str, float]] = {}

        for pred_stem, row_label in dataset_list:
            pred_csv = PRED_ROOT / model / f"{pred_stem}_predictions.csv"
            if not pred_csv.is_file():
                print(f"  [SKIP] not found: {pred_csv.name}")
                continue
            metrics = compute_overall(pred_csv)
            overall_by_row[row_label] = metrics
            print(
                f"  {row_label}: AUROC={metrics['AUROC']:.4f}  AUPRG={metrics['AUPRG']:.4f}"
                f"  DRMSCE={metrics['DRMSCE']:.4f}  EUR={metrics['EUR']:.4f}"
            )

        if not overall_by_row:
            print(f"  [SKIP] no prediction CSVs found for {model}")
            continue

        # Update shared tables directory
        for metric in METRICS:
            shared_path = TABLES_DIR / f"table_{metric}_{model}.csv"
            if shared_path.is_file():
                prepend_overall_column(shared_path, overall_by_row)

        # Update per-model tables directory
        for metric in METRICS:
            per_model_path = PRED_ROOT / model / f"table_{metric}.csv"
            if per_model_path.is_file():
                prepend_overall_column(per_model_path, overall_by_row)

    print("\nDone.")


if __name__ == "__main__":
    main()

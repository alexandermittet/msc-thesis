"""
By-metric heatmaps for post-processing fairness mitigation.

Matches the visual style of the fairness-detection section (plot_ctrl_lr_xgb_comparison.py):
  - rocket colormap, white cell borders, .4f annotation
  - 10 subgroup columns: men, women, men_SES1-4, women_SES1-4

Row structure (12 rows = 4 methods × 3 datasets):
  No Mitigation / Unconfounded
  No Mitigation / latentMDD
  No Mitigation / latentMDD+SES
  EqOdds / Unconfounded  ...
  Multicalib / latentMDD+SES

Thick separator lines divide method groups.

Outputs:
  plots/ctrl/mitigation/by_metric/{METRIC}_{model}.pdf

Usage:
  uv run python scripts/mitigation/post/plot_mitigation_by_metric.py
  uv run python scripts/mitigation/post/plot_mitigation_by_metric.py --models lr --metrics AUROC
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns

_HERE    = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS / "fairness.old"))

from mitigation.post.config import MITIGATED_PRED_ROOT  # type: ignore
from fairness_metrics_common import (  # type: ignore
    auroc_score_safe, auprg_score_safe, drmsce_score_safe, eur_score_safe,
)

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation" / "by_metric"

# ── constants ─────────────────────────────────────────────────────────────────
METHODS = ["eq_odds", "cal_eq_odds", "multicalib"]
METHOD_DIR = {
    "eq_odds":     "post_eq_odds",
    "cal_eq_odds": "post_cal_eq_odds",
    "multicalib":  "post_multicalib",
}
METHOD_ORDER   = ["No Mitigation", "eq_odds", "cal_eq_odds", "multicalib"]
METHOD_DISPLAY = {
    "No Mitigation": "No Mitigation",
    "eq_odds":       "EqOdds",
    "cal_eq_odds":   "CalEqOdds",
    "multicalib":    "Multicalib",
}

MODELS_ALL = ["lr", "xgb", "tabpfn", "fttransformer"]
MODEL_DISPLAY = {
    "lr":            "LR",
    "xgb":           "XGBoost",
    "tabpfn":        "TabPFN",
    "fttransformer": "FT-Transformer",
}

DATASET_ORDER = ["Unconfounded", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Unconfounded":  "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

ALL_COLS = [
    "overall",
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]

METRICS_ALL = ["AUROC", "AUPRG", "EUR", "DRMSCE"]
METRIC_CMAPS = {
    "AUROC":  sns.color_palette("rocket",   as_cmap=True),
    "AUPRG":  sns.color_palette("rocket",   as_cmap=True),
    "EUR":    sns.color_palette("rocket",   as_cmap=True),
    "DRMSCE": sns.color_palette("rocket_r", as_cmap=True),
}
NAN_COLOR = "#d0d0d0"


# ── data loading ──────────────────────────────────────────────────────────────

def _load_csv(method: str, model: str, dataset: str) -> pd.DataFrame | None:
    fname = f"{dataset}_{model}_{method}_predictions.csv"
    path  = MITIGATED_PRED_ROOT / METHOD_DIR[method] / model / fname
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def _subgroup_metrics(df: pd.DataFrame, prob_col: str) -> dict[str, dict[str, float]]:
    gender = df["Gender"].values
    ses    = df["SES_orig"].values if "SES_orig" in df.columns else None
    y_true = df["y_true"].values.astype(int)
    y_prob = df[prob_col].values.astype(float)

    masks: dict[str, np.ndarray] = {
        "overall": np.ones(len(gender), dtype=bool),
        "men":     gender == "Male",
        "women":   gender == "Female",
    }
    if ses is not None:
        for s in range(1, 5):
            masks[f"men_SES{s}"]   = (gender == "Male")   & (ses == s)
            masks[f"women_SES{s}"] = (gender == "Female") & (ses == s)

    results: dict[str, dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sg, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            n = int(np.sum(mask))
            if n == 0:
                results[sg] = {m: np.nan for m in METRICS_ALL}
            else:
                yt, yp = y_true[mask], y_prob[mask]
                results[sg] = {
                    "AUROC":  auroc_score_safe(yt, yp),
                    "AUPRG":  auprg_score_safe(yt, yp),
                    "DRMSCE": drmsce_score_safe(yt, yp),
                    "EUR":    eur_score_safe(y_true, y_prob, group_mask=mask),
                }
    return results


def collect_all_metrics() -> pd.DataFrame:
    """
    Returns long DataFrame: method, model, dataset, subgroup, AUROC, AUPRG, DRMSCE, EUR
    No Mitigation is taken from y_prob_orig in the first method's file.
    """
    records: list[dict] = []
    for method in METHODS:
        for model in MODELS_ALL:
            for dataset in DATASET_ORDER:
                df = _load_csv(method, model, dataset)
                if df is None:
                    continue
                if method == METHODS[0]:
                    for sg, vals in _subgroup_metrics(df, "y_prob_orig").items():
                        records.append({"method": "No Mitigation", "model": model,
                                        "dataset": dataset, "subgroup": sg, **vals})
                for sg, vals in _subgroup_metrics(df, "y_prob").items():
                    records.append({"method": method, "model": model,
                                    "dataset": dataset, "subgroup": sg, **vals})
    return pd.DataFrame(records)


# ── heatmap rendering ─────────────────────────────────────────────────────────

def _build_panel_df(
    metrics_df: pd.DataFrame,
    model: str,
    metric: str,
) -> pd.DataFrame:
    """
    12 rows = 4 methods × 3 datasets, in METHOD_ORDER within each dataset group.
    Columns = ALL_COLS.
    """
    rows, index = [], []
    for method in METHOD_ORDER:
        for dataset in DATASET_ORDER:
            sub = metrics_df[
                (metrics_df["model"]   == model)  &
                (metrics_df["dataset"] == dataset) &
                (metrics_df["method"]  == method)
            ]
            row = {}
            for col in ALL_COLS:
                match = sub[sub["subgroup"] == col]
                row[col] = float(match[metric].iloc[0]) if len(match) > 0 else np.nan
            rows.append(row)
            index.append((method, dataset))
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df.index = pd.MultiIndex.from_tuples(index, names=["method", "dataset"])
    return df


def _plot_heatmap(
    ax: plt.Axes,
    panel_df: pd.DataFrame,
    metric: str,
    vmin: float,
    vmax: float,
) -> None:
    cmap_obj = METRIC_CMAPS.get(metric, METRIC_CMAPS["AUROC"])
    norm     = mcolors.Normalize(vmin=vmin, vmax=vmax)

    cols   = list(panel_df.columns)
    n_rows = len(panel_df)
    n_cols = len(cols)
    values = panel_df.values.astype(float)

    n_datasets = len(DATASET_ORDER)

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val   = values[r_idx, c_idx]
            y_pos = n_rows - r_idx - 1
            face  = NAN_COLOR if np.isnan(val) else cmap_obj(norm(val))
            ax.add_patch(plt.Rectangle(
                [c_idx, y_pos], 1, 1,
                color=face, ec="white", lw=0.8,
            ))
    # Thick separators between method groups (every n_datasets rows from the top)
    for sep in range(1, len(METHOD_ORDER)):
        ax.axhline(y=n_rows - sep * n_datasets, color="#333333", lw=2.0, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)

    # X ticks — rotated 45° like in the fairness-detection heatmaps
    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)

    # Y ticks — method + dataset label, reversed for bottom-up cell order
    y_labels = []
    for method, dataset in reversed(panel_df.index):
        ds_disp  = DATASET_DISPLAY.get(dataset, dataset)
        mth_disp = METHOD_DISPLAY.get(method, method)
        y_labels.append(f"{mth_disp} / {ds_disp}")
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(y_labels, fontsize=6.5)

    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=6)


# ── per-metric per-model figure ───────────────────────────────────────────────

def make_by_metric_figure(
    metrics_df: pd.DataFrame,
    metric: str,
    model: str,
    global_bounds: dict[str, tuple[float, float]],
) -> Path:
    panel_df = _build_panel_df(metrics_df, model, metric)
    vmin, vmax = global_bounds[metric]

    n_rows = len(panel_df)
    row_h  = 0.65  # inches per heatmap row
    fig, ax = plt.subplots(figsize=(11, n_rows * row_h + 1.2))
    _plot_heatmap(ax, panel_df, metric, vmin, vmax)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{metric}_{model}.pdf"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── global bounds ─────────────────────────────────────────────────────────────

def compute_global_bounds(metrics_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for metric in METRICS_ALL:
        vals = metrics_df[metric].dropna().tolist()
        if not vals:
            bounds[metric] = (0.0, 1.0)
            continue
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if np.isclose(lo, hi):
            lo -= 0.01; hi += 0.01
        bounds[metric] = (lo, hi)
        print(f"  {metric}: [{lo:.4f}, {hi:.4f}]")
    return bounds


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",  nargs="+", default=MODELS_ALL)
    parser.add_argument("--metrics", nargs="+", default=METRICS_ALL)
    args = parser.parse_args()

    print("Loading metrics from all prediction CSVs…")
    metrics_df = collect_all_metrics()
    print(f"  {len(metrics_df)} rows collected")

    print("Computing global colour bounds…")
    bounds = compute_global_bounds(metrics_df)

    for metric in args.metrics:
        for model in args.models:
            out = make_by_metric_figure(metrics_df, metric, model, bounds)
            print(f"  Saved → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

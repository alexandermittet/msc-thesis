"""
Before/after comparison heatmaps for post-processing fairness mitigation.

For each of the 4 models, compares four conditions:
  Baseline (no mitigation) / EqOdds / CalEqOdds / Multicalib
across the three controlled datasets (Original, latentMDD, latentMDD+SES).

Figures produced:
  plots/ctrl/mitigation/mitigation_eur_heatmap.pdf   — EUR (Independence)
  plots/ctrl/mitigation/mitigation_auroc_heatmap.pdf — AUROC (Separation / stability check)

Usage:
  uv run python scripts/mitigation/post/plot_mitigation_heatmaps.py
"""

from __future__ import annotations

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
from fairness_metrics_common import auroc_score_safe, eur_score_safe  # type: ignore

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation"

# ── constants ─────────────────────────────────────────────────────────────────
METHODS = ["eq_odds", "cal_eq_odds", "multicalib"]
METHOD_DIR = {
    "eq_odds":     "post_eq_odds",
    "cal_eq_odds": "post_cal_eq_odds",
    "multicalib":  "post_multicalib",
}
METHOD_ORDER = ["Baseline", "eq_odds", "cal_eq_odds", "multicalib"]
METHOD_DISPLAY = {
    "Baseline":    "No Mitigation",
    "eq_odds":     "EqOdds",
    "cal_eq_odds": "CalEqOdds",
    "multicalib":  "Multicalib",
}

MODELS = ["lr", "xgb", "tabpfn", "fttransformer"]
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
DATASET_COLORS = {
    "Unconfounded":  "#4d9221",
    "latentMDD":     "#d6604d",
    "latentMDD+SES": "#4393c3",
}

GENDER_COLS = ["men", "women"]

METRIC_CMAPS = {
    "AUROC": sns.color_palette("rocket", as_cmap=True),
    "EUR":   sns.color_palette("rocket", as_cmap=True),
}
NAN_COLOR = "#d0d0d0"


# ── data loading ──────────────────────────────────────────────────────────────
def _load_csv(method: str, model: str, dataset: str) -> pd.DataFrame | None:
    fname = f"{dataset}_{model}_{method}_predictions.csv"
    path  = MITIGATED_PRED_ROOT / METHOD_DIR[method] / model / fname
    if not path.is_file():
        print(f"  [SKIP] {path.name}")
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
        "men":   gender == "Male",
        "women": gender == "Female",
    }
    if ses is not None:
        for s in range(1, 5):
            masks[f"men_SES{s}"]   = (gender == "Male")   & (ses == s)
            masks[f"women_SES{s}"] = (gender == "Female") & (ses == s)

    results: dict[str, dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sg_name, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            if np.sum(mask) == 0:
                results[sg_name] = {"AUROC": np.nan, "EUR": np.nan}
            else:
                yt, yp = y_true[mask], y_prob[mask]
                results[sg_name] = {
                    "AUROC": auroc_score_safe(yt, yp),
                    "EUR":   eur_score_safe(y_true, y_prob, group_mask=mask),
                }
    return results


def collect_all_metrics() -> pd.DataFrame:
    """
    Load all 36 mitigated prediction CSVs and compute AUROC + EUR for both
    y_prob_orig (Baseline) and y_prob (mitigation method).

    Returns a long DataFrame:  method, model, dataset, subgroup, AUROC, EUR
    """
    records: list[dict] = []
    for method in METHODS:
        for model in MODELS:
            for dataset in DATASET_ORDER:
                df = _load_csv(method, model, dataset)
                if df is None:
                    continue
                # Baseline metrics from y_prob_orig — added once (via first method to avoid dupes)
                if method == METHODS[0]:
                    for sg, vals in _subgroup_metrics(df, "y_prob_orig").items():
                        records.append({"method": "Baseline", "model": model,
                                        "dataset": dataset, "subgroup": sg, **vals})
                # Mitigated metrics from y_prob
                for sg, vals in _subgroup_metrics(df, "y_prob").items():
                    records.append({"method": method, "model": model,
                                    "dataset": dataset, "subgroup": sg, **vals})
    return pd.DataFrame(records)


# ── heatmap rendering ─────────────────────────────────────────────────────────
def _build_panel_df(
    metrics_df: pd.DataFrame,
    model: str,
    metric: str,
    cols: list[str],
) -> pd.DataFrame:
    """
    Build a wide DataFrame for one panel.
      Rows : 12 = 3 datasets × 4 methods  (METHOD_ORDER within each dataset)
      Cols : gender subgroup names
    """
    rows, index = [], []
    for dataset in DATASET_ORDER:
        for method in METHOD_ORDER:
            sub = metrics_df[
                (metrics_df["model"] == model) &
                (metrics_df["dataset"] == dataset) &
                (metrics_df["method"] == method)
            ]
            row = {}
            for col in cols:
                match = sub[sub["subgroup"] == col]
                row[col] = float(match[metric].iloc[0]) if len(match) > 0 else np.nan
            rows.append(row)
            index.append((dataset, method))
    df = pd.DataFrame(rows, columns=cols)
    df.index = pd.MultiIndex.from_tuples(index, names=["dataset", "method"])
    return df


def _plot_panel(
    ax: plt.Axes,
    panel_df: pd.DataFrame,
    metric: str,
    model: str,
    vmin: float,
    vmax: float,
) -> None:
    cmap_obj = METRIC_CMAPS.get(metric, METRIC_CMAPS["AUROC"])
    norm     = mcolors.Normalize(vmin=vmin, vmax=vmax)

    cols   = list(panel_df.columns)
    n_rows = len(panel_df)
    n_cols = len(cols)
    values = panel_df.values.astype(float)

    # Draw cells
    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val   = values[r_idx, c_idx]
            y_pos = n_rows - r_idx - 1
            face  = NAN_COLOR if np.isnan(val) else cmap_obj(norm(val))
            ax.add_patch(plt.Rectangle(
                [c_idx, y_pos], 1, 1,
                color=face, ec="white", lw=0.8,
            ))

    # Separator lines between dataset groups (after row 4 and row 8 from top)
    for sep_row in [4, 8]:
        ax.axhline(y=n_rows - sep_row, color="#444444", lw=1.8, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)

    # X ticks
    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, fontsize=10)

    # Y ticks: method labels (reversed for bottom-up cell coordinates)
    method_labels = [METHOD_DISPLAY.get(m, m) for (_, m) in reversed(panel_df.index)]
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(method_labels, fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Dataset group labels — rotated to read top-to-bottom, hugging the heatmap
    for d_idx, dataset in enumerate(DATASET_ORDER):
        y_mid = n_rows - d_idx * 4 - 2
        label = DATASET_DISPLAY.get(dataset, dataset)
        ax.text(
            n_cols + 0.08, y_mid, label,
            ha="center", va="center", clip_on=False,
            fontsize=8, color="black", rotation=-90,
        )

    ax.set_title(MODEL_DISPLAY.get(model, model.upper()), fontsize=11, pad=7)

    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.05, pad=0.08)
    cbar.ax.tick_params(labelsize=6.5)


def make_heatmap_figure(metrics_df: pd.DataFrame, metric: str) -> list[Path]:
    # Global colour bounds across all models & methods — kept consistent across per-model files
    vals = metrics_df[
        metrics_df["subgroup"].isin(GENDER_COLS)
    ][metric].dropna().tolist()
    vmin = float(np.min(vals)) if vals else 0.0
    vmax = float(np.max(vals)) if vals else 1.0
    if np.isclose(vmin, vmax):
        vmin -= 0.01
        vmax += 0.01
    print(f"  {metric}: global range [{vmin:.4f}, {vmax:.4f}]")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_paths = []
    for model in MODELS:
        fig, ax = plt.subplots(1, 1, figsize=(5, 9))
        panel_df = _build_panel_df(metrics_df, model, metric, GENDER_COLS)
        _plot_panel(ax, panel_df, metric, model, vmin, vmax)
        out = OUT_DIR / f"mitigation_{metric.lower()}_{model}.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out}")
        out_paths.append(out)
    return out_paths


def main() -> None:
    print("Collecting metrics from all 36 prediction CSVs…")
    metrics_df = collect_all_metrics()
    print(f"  {len(metrics_df)} rows in long-format table")

    for metric in ["EUR", "AUROC"]:
        print(f"\nBuilding {metric} heatmap…")
        make_heatmap_figure(metrics_df, metric)

    print("\nDone.")


if __name__ == "__main__":
    main()

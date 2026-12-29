"""
Before/after comparison heatmaps for in-processing fairness mitigation.

For each applicable model/method pair:
  LR  : Baseline vs ExponentiatedGradient
  XGB : Baseline vs ExponentiatedGradient
  FTT : Baseline vs AdversarialDebiasing

Layout: 3 panels, each with 6 rows (3 datasets × 2 conditions) × 2 cols (men/women).

Figures produced:
  plots/ctrl/mitigation/inproc_eur_heatmap.pdf
  plots/ctrl/mitigation/inproc_auroc_heatmap.pdf

Usage:
  uv run python scripts/mitigation/inproc/plot_inproc_heatmaps.py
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

from mitigation.inproc.config import MITIGATED_PRED_ROOT  # type: ignore
from fairness_metrics_common import auroc_score_safe, eur_score_safe  # type: ignore

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
BASELINE_ROOT = PROJECT_ROOT / "data" / "ctrl_outputs"
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl" / "mitigation"

DATASET_ORDER = ["Original", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Original":      "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}
DATASET_COLORS = {
    "Original":      "#4d9221",
    "latentMDD":     "#d6604d",
    "latentMDD+SES": "#4393c3",
}

GENDER_COLS = ["men", "women"]

METRIC_CMAPS = {
    "AUROC": sns.color_palette("rocket", as_cmap=True),
    "EUR":   sns.color_palette("rocket", as_cmap=True),
}
NAN_COLOR = "#d0d0d0"

# Models and their in-processing method + display label (primary methods only — 3-panel overview)
MODEL_METHOD = {
    "lr":            ("exp_gradient",          "ExpGrad"),
    "xgb":           ("exp_gradient",          "ExpGrad"),
    "fttransformer": ("adversarial_debiasing", "AdvDebias"),
}
MODEL_DISPLAY = {
    "lr":            "LR",
    "xgb":           "XGBoost",
    "fttransformer": "FT-Transformer",
}
MODEL_ACTUAL = {
    "lr":            "lr",
    "xgb":           "xgb",
    "fttransformer": "fttransformer",
}
COND_ORDER   = ["Baseline", "mitigated"]
COND_DISPLAY = {"Baseline": "No Mitigation", "mitigated": None}  # filled per model below


# ── data loading ──────────────────────────────────────────────────────────────

def _load_baseline(model: str, dataset: str) -> pd.DataFrame | None:
    actual = MODEL_ACTUAL.get(model, model)
    p = BASELINE_ROOT / actual / f"{dataset}_{actual}_predictions.csv"
    if not p.is_file():
        print(f"  [SKIP baseline] {p.name}")
        return None
    df = pd.read_csv(p)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def _load_inproc(model: str, dataset: str) -> pd.DataFrame | None:
    method_dir, _ = MODEL_METHOD[model]
    actual = MODEL_ACTUAL.get(model, model)
    fname = f"{dataset}_{actual}_{method_dir}_predictions.csv"
    p     = MITIGATED_PRED_ROOT / "in" / method_dir / actual / fname
    if not p.is_file():
        print(f"  [SKIP inproc] {p.name}")
        return None
    return pd.read_csv(p)


def _subgroup_metrics(df: pd.DataFrame, prob_col: str = "y_prob") -> dict[str, dict[str, float]]:
    gender = df["Gender"].values
    y_true = df["y_true"].values.astype(int)
    y_prob = df[prob_col].values.astype(float)

    masks: dict[str, np.ndarray] = {
        "men":   gender == "Male",
        "women": gender == "Female",
    }
    results: dict[str, dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sg, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            if np.sum(mask) == 0:
                results[sg] = {"AUROC": np.nan, "EUR": np.nan}
            else:
                yt, yp = y_true[mask], y_prob[mask]
                results[sg] = {
                    "AUROC": auroc_score_safe(yt, yp),
                    "EUR":   eur_score_safe(y_true, y_prob, group_mask=mask),
                }
    return results


def collect_all_metrics() -> pd.DataFrame:
    records: list[dict] = []
    for model in MODEL_METHOD:
        for dataset in DATASET_ORDER:
            bl_df = _load_baseline(model, dataset)
            in_df = _load_inproc(model, dataset)
            if bl_df is not None:
                for sg, vals in _subgroup_metrics(bl_df, "y_prob").items():
                    records.append({"cond": "Baseline", "model": model,
                                    "dataset": dataset, "subgroup": sg, **vals})
            if in_df is not None:
                for sg, vals in _subgroup_metrics(in_df, "y_prob").items():
                    records.append({"cond": "mitigated", "model": model,
                                    "dataset": dataset, "subgroup": sg, **vals})
    return pd.DataFrame(records)


# ── heatmap rendering ─────────────────────────────────────────────────────────

def _build_panel_df(
    metrics_df: pd.DataFrame,
    model: str,
    metric: str,
) -> pd.DataFrame:
    _, method_label = MODEL_METHOD[model]
    cond_labels = {"Baseline": "Baseline", "mitigated": method_label}

    rows, index = [], []
    for dataset in DATASET_ORDER:
        for cond in COND_ORDER:
            sub = metrics_df[
                (metrics_df["model"] == model) &
                (metrics_df["dataset"] == dataset) &
                (metrics_df["cond"] == cond)
            ]
            row = {}
            for col in GENDER_COLS:
                match = sub[sub["subgroup"] == col]
                row[col] = float(match[metric].iloc[0]) if len(match) > 0 else np.nan
            rows.append(row)
            index.append((dataset, cond_labels[cond]))
    df = pd.DataFrame(rows, columns=GENDER_COLS)
    df.index = pd.MultiIndex.from_tuples(index, names=["dataset", "cond"])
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

    n_conds = len(COND_ORDER)

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val   = values[r_idx, c_idx]
            y_pos = n_rows - r_idx - 1
            face  = NAN_COLOR if np.isnan(val) else cmap_obj(norm(val))
            ax.add_patch(plt.Rectangle(
                [c_idx, y_pos], 1, 1,
                color=face, ec="white", lw=0.8,
            ))

    # Separator lines between dataset groups
    for sep_row in [n_conds, 2 * n_conds]:
        ax.axhline(y=n_rows - sep_row, color="#444444", lw=1.8, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)

    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, fontsize=10)

    cond_labels = [label for (_, label) in reversed(panel_df.index)]
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(cond_labels, fontsize=8.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Dataset group labels — rotated to read top-to-bottom, hugging the heatmap
    for d_idx, dataset in enumerate(DATASET_ORDER):
        y_mid = n_rows - d_idx * n_conds - 1.0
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


def make_heatmap_figure(metrics_df: pd.DataFrame, metric: str) -> Path:
    vals = metrics_df[
        metrics_df["subgroup"].isin(GENDER_COLS)
    ][metric].dropna().tolist()
    vmin = float(np.min(vals)) if vals else 0.0
    vmax = float(np.max(vals)) if vals else 1.0
    if np.isclose(vmin, vmax):
        vmin -= 0.01
        vmax += 0.01
    print(f"  {metric}: global range [{vmin:.4f}, {vmax:.4f}]")

    models = list(MODEL_METHOD.keys())
    fig, axes = plt.subplots(1, 3, figsize=(13, 7))
    fig.subplots_adjust(wspace=0.45)

    for idx, model in enumerate(models):
        ax       = axes[idx]
        panel_df = _build_panel_df(metrics_df, model, metric)
        _plot_panel(ax, panel_df, metric, model, vmin, vmax)

    direction = "higher = fairer" if metric == "EUR" else "higher = better"
    fig.suptitle(
        f"In-processing mitigation — {metric} ({direction})\n"
        "Rows: condition within each dataset  |  Columns: gender subgroups",
        fontsize=11, fontweight="bold", y=1.00,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"inproc_{metric.lower()}_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")
    return out


def main() -> None:
    print("Collecting metrics from in-processing prediction CSVs…")
    metrics_df = collect_all_metrics()
    print(f"  {len(metrics_df)} rows in long-format table")

    for metric in ["EUR", "AUROC"]:
        print(f"\nBuilding {metric} heatmap…")
        make_heatmap_figure(metrics_df, metric)

    print("\nDone.")


if __name__ == "__main__":
    main()

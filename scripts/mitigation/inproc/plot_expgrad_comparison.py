"""
Comparison plot: gender-only ExpGrad vs intersectional ExpGrad (LR, EqOdds).

Answers: "If you give the algorithm Gender×SES information instead of just Gender,
does mitigation improve, and by how much?"

Layout: one figure with two heatmap panels (EUR left, AUROC right).
Rows: 9 (3 conditions × 3 datasets), with thick separators between condition groups.
Columns: 10 subgroup cells (2 marginal + 8 intersectional).

Conditions:
  - No Mitigation
  - ExpGrad (Gender only)
  - ExpGrad (Gender×SES intersectional)

Output: plots/ctrl/mitigation/expgrad_comparison_lr.pdf

Usage:
  uv run python scripts/mitigation/inproc/plot_expgrad_comparison.py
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

from mitigation.inproc.config import PRED_ROOT, MITIGATED_PRED_ROOT  # type: ignore
from fairness_metrics_common import (  # type: ignore
    auroc_score_safe, auprg_score_safe, drmsce_score_safe, eur_score_safe,
)

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation"

DATASET_ORDER   = ["Unconfounded", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Unconfounded":  "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

SUBGROUP_COLS = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]

CONDITIONS = [
    ("No Mitigation",           "baseline"),
    ("ExpGrad\n(Gender only)",  "exp_gradient"),
    ("ExpGrad\n(Gender×SES)",   "exp_gradient_isect"),
]

NAN_COLOR = "#d0d0d0"
CMAP_EUR   = sns.color_palette("rocket",   as_cmap=True)
CMAP_AUROC = sns.color_palette("rocket",   as_cmap=True)


# ── data loading ──────────────────────────────────────────────────────────────

def _load_predictions(source: str, dataset: str) -> pd.DataFrame | None:
    if source == "baseline":
        path = PRED_ROOT / "lr" / f"{dataset}_lr_predictions.csv"
    else:
        path = MITIGATED_PRED_ROOT / "in" / source / "lr" / f"{dataset}_lr_{source}_predictions.csv"

    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def _subgroup_metrics(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    gender = df["Gender"].values
    ses    = df["SES_orig"].values if "SES_orig" in df.columns else None
    y_true = df["y_true"].values.astype(int)
    y_prob = df["y_prob"].values.astype(float)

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
        for sg, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            if np.sum(mask) == 0:
                results[sg] = {"EUR": np.nan, "AUROC": np.nan}
            else:
                yt, yp = y_true[mask], y_prob[mask]
                results[sg] = {
                    "AUROC": auroc_score_safe(yt, yp),
                    "EUR":   eur_score_safe(y_true, y_prob, group_mask=mask),
                }
    return results


def collect_data() -> pd.DataFrame:
    records = []
    for cond_label, source in CONDITIONS:
        for dataset in DATASET_ORDER:
            df = _load_predictions(source, dataset)
            if df is None:
                print(f"  Missing: {source} / {dataset}")
                continue
            metrics = _subgroup_metrics(df)
            for sg in SUBGROUP_COLS:
                m = metrics.get(sg, {"EUR": np.nan, "AUROC": np.nan})
                records.append({
                    "condition": cond_label,
                    "dataset":   dataset,
                    "subgroup":  sg,
                    "EUR":       m["EUR"],
                    "AUROC":     m["AUROC"],
                })
    return pd.DataFrame(records)


# ── heatmap panel ─────────────────────────────────────────────────────────────

def _draw_heatmap(ax: plt.Axes, matrix: np.ndarray, row_labels: list[str],
                  col_labels: list[str], cmap, vmin: float, vmax: float,
                  sep_after_rows: list[int]) -> None:
    norm    = mcolors.Normalize(vmin=vmin, vmax=vmax)
    n_rows, n_cols = matrix.shape

    for r in range(n_rows):
        for c in range(n_cols):
            val   = matrix[r, c]
            y_pos = n_rows - r - 1
            face  = NAN_COLOR if np.isnan(val) else cmap(norm(val))
            ax.add_patch(plt.Rectangle(
                [c, y_pos], 1, 1,
                color=face, ec="white", lw=0.7, zorder=1,
            ))
            if not np.isnan(val):
                ax.text(c + 0.5, y_pos + 0.5, f"{val:.3f}",
                        ha="center", va="center", fontsize=5.0,
                        color="white" if norm(val) > 0.5 else "black")

    # Thick separators between condition groups
    for sep in sep_after_rows:
        y = n_rows - sep
        ax.axhline(y=y, color="#222222", lw=2.0, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(list(reversed(row_labels)), fontsize=6.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=6)


def make_plot(data: pd.DataFrame) -> Path:
    n_datasets   = len(DATASET_ORDER)
    n_conditions = len(CONDITIONS)
    n_rows_total = n_datasets * n_conditions  # 9
    sep_after    = [n_datasets, 2 * n_datasets]  # rows 3 and 6

    row_labels = []
    for cond_label, _ in CONDITIONS:
        for ds in DATASET_ORDER:
            row_labels.append(f"{DATASET_DISPLAY[ds]}  /  {cond_label.replace(chr(10), ' ')}")

    # Build matrices: rows = conditions×datasets, cols = subgroups
    def _build_matrix(metric: str) -> np.ndarray:
        mat = np.full((n_rows_total, len(SUBGROUP_COLS)), np.nan)
        for r_idx, (cond_label, _) in enumerate(CONDITIONS):
            for d_idx, ds in enumerate(DATASET_ORDER):
                row = r_idx * n_datasets + d_idx
                for c_idx, sg in enumerate(SUBGROUP_COLS):
                    sub = data[
                        (data["condition"] == cond_label) &
                        (data["dataset"]   == ds) &
                        (data["subgroup"]  == sg)
                    ]
                    if len(sub) > 0:
                        mat[row, c_idx] = float(sub[metric].iloc[0])
        return mat

    eur_mat   = _build_matrix("EUR")
    auroc_mat = _build_matrix("AUROC")

    # Global bounds per metric
    def _bounds(mat: np.ndarray) -> tuple[float, float]:
        vals = mat[~np.isnan(mat)]
        lo, hi = float(vals.min()), float(vals.max())
        pad = max((hi - lo) * 0.05, 0.005)
        return lo - pad, hi + pad

    eur_bounds   = _bounds(eur_mat)
    auroc_bounds = _bounds(auroc_mat)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, n_rows_total * 0.72 + 2.0),
        gridspec_kw={"wspace": 0.35},
    )

    _draw_heatmap(axes[0], eur_mat,   row_labels, SUBGROUP_COLS,
                  CMAP_EUR,   *eur_bounds,   sep_after)
    axes[0].set_title("EUR  (higher = fairer)", fontsize=10, pad=8)

    _draw_heatmap(axes[1], auroc_mat, row_labels, SUBGROUP_COLS,
                  CMAP_AUROC, *auroc_bounds, sep_after)
    axes[1].set_title("AUROC  (higher = better)", fontsize=10, pad=8)

    fig.suptitle(
        "LR: gender-only ExpGrad vs intersectional ExpGrad (Gender×SES)\n"
        "EqualizedOdds constraint  —  rows separated by condition",
        fontsize=9, y=1.01,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "expgrad_comparison_lr.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("Loading predictions and computing metrics…")
    data = collect_data()
    print(f"  {len(data)} rows")

    out = make_plot(data)
    print(f"\nSaved → {out.relative_to(PROJECT_ROOT)}")

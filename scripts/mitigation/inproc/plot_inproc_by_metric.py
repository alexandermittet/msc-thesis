"""
By-metric heatmaps for in-processing fairness mitigation.

Same visual style as plot_mitigation_by_metric.py (rocket cmap, 10 subgroup cols,
white cell borders, .4f annotation). Two conditions per model:

  LR, XGB       : No Mitigation  vs  ExpGrad
  FT-Transformer: No Mitigation  vs  AdvDebias
  (TabPFN skipped — no in-processing method)

Row structure (6 rows = 2 conditions × 3 datasets):
  No Mitigation / Unconfounded
  No Mitigation / latentMDD
  No Mitigation / latentMDD+SES
  ExpGrad (or AdvDebias) / Unconfounded  ...

Outputs:
  plots/ctrl/mitigation/inproc_by_metric/{METRIC}_{model}.pdf

Usage:
  uv run python scripts/mitigation/inproc/plot_inproc_by_metric.py
  uv run python scripts/mitigation/inproc/plot_inproc_by_metric.py --models lr --metrics AUROC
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

from mitigation.inproc.config import PRED_ROOT, MITIGATED_PRED_ROOT  # type: ignore
from fairness_metrics_common import (  # type: ignore
    auroc_score_safe, auprg_score_safe, drmsce_score_safe, eur_score_safe,
)

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation" / "inproc_by_metric"

DATASET_ORDER = ["Original", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Original":      "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

MODEL_METHOD = {
    "lr":            ("exp_gradient",              "ExpGrad"),
    "xgb":           ("exp_gradient",              "ExpGrad"),
    "fttransformer": ("adversarial_debiasing",     "AdvDebias"),
    "lr_dp":         ("exp_gradient_dp",           "ExpGrad-DP"),
    "xgb_dp":        ("exp_gradient_dp",           "ExpGrad-DP"),
    "lr_zafar":      ("zafar",                     "Zafar"),
    # "lr_adv":        ("adversarial_debiasing_lr",  "AdvDebias-LR"),  # MUTED: AdvDebias only supported for FT-Transformer
}
MODEL_DISPLAY = {
    "lr":            "LR",
    "xgb":           "XGBoost",
    "fttransformer": "FT-Transformer",
    "lr_dp":         "LR",
    "xgb_dp":        "XGBoost",
    "lr_zafar":      "LR",
    # "lr_adv":        "LR",  # MUTED
}
# Maps virtual model keys to the actual model identifier used in file paths/names.
MODEL_ACTUAL = {
    "lr":            "lr",
    "xgb":           "xgb",
    "fttransformer": "fttransformer",
    "lr_dp":         "lr",
    "xgb_dp":        "xgb",
    "lr_zafar":      "lr",
    # "lr_adv":        "lr",  # MUTED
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

def _load_baseline(model: str, dataset: str) -> pd.DataFrame | None:
    actual = MODEL_ACTUAL.get(model, model)
    path = PRED_ROOT / actual / f"{dataset}_{actual}_predictions.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def _load_inproc(model: str, dataset: str) -> pd.DataFrame | None:
    method_dir, _ = MODEL_METHOD[model]
    actual = MODEL_ACTUAL.get(model, model)
    fname = f"{dataset}_{actual}_{method_dir}_predictions.csv"
    path  = MITIGATED_PRED_ROOT / "in" / method_dir / actual / fname
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def _subgroup_metrics(df: pd.DataFrame, prob_col: str = "y_prob") -> dict[str, dict[str, float]]:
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
            if np.sum(mask) == 0:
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


def collect_metrics(model: str) -> pd.DataFrame:
    _, method_label = MODEL_METHOD[model]
    records: list[dict] = []
    for dataset in DATASET_ORDER:
        bl = _load_baseline(model, dataset)
        ip = _load_inproc(model, dataset)
        if bl is not None:
            for sg, vals in _subgroup_metrics(bl, "y_prob").items():
                records.append({"cond": "No Mitigation", "dataset": dataset, "subgroup": sg, **vals})
        if ip is not None:
            for sg, vals in _subgroup_metrics(ip, "y_prob").items():
                records.append({"cond": method_label, "dataset": dataset, "subgroup": sg, **vals})
    return pd.DataFrame(records)


# ── heatmap rendering ─────────────────────────────────────────────────────────

def _build_panel_df(
    metrics_df: pd.DataFrame,
    model: str,
    metric: str,
) -> pd.DataFrame:
    _, method_label = MODEL_METHOD[model]
    cond_order = ["No Mitigation", method_label]
    rows, index = [], []
    for cond in cond_order:
        for dataset in DATASET_ORDER:
            sub = metrics_df[
                (metrics_df["cond"]    == cond) &
                (metrics_df["dataset"] == dataset)
            ]
            row = {}
            for col in ALL_COLS:
                match = sub[sub["subgroup"] == col]
                row[col] = float(match[metric].iloc[0]) if len(match) > 0 else np.nan
            rows.append(row)
            index.append((cond, dataset))
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df.index = pd.MultiIndex.from_tuples(index, names=["cond", "dataset"])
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

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val   = values[r_idx, c_idx]
            y_pos = n_rows - r_idx - 1
            face  = NAN_COLOR if np.isnan(val) else cmap_obj(norm(val))
            ax.add_patch(plt.Rectangle(
                [c_idx, y_pos], 1, 1,
                color=face, ec="white", lw=0.8,
            ))
    # Separator between the two condition groups (after first 3 rows from top)
    ax.axhline(y=n_rows - len(DATASET_ORDER), color="#333333", lw=2.0, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)

    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)

    y_labels = [
        f"{DATASET_DISPLAY.get(ds, ds)} / {cond}"
        for cond, ds in reversed(panel_df.index)
    ]
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(y_labels, fontsize=6.5)

    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=6)


def make_figure(metrics_df: pd.DataFrame, metric: str, model: str, bounds: dict) -> Path:
    panel_df = _build_panel_df(metrics_df, model, metric)
    vmin, vmax = bounds[metric]

    n_rows = len(panel_df)
    fig, ax = plt.subplots(figsize=(11, n_rows * 0.65 + 1.2))
    _plot_heatmap(ax, panel_df, metric, vmin, vmax)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{metric}_{model}.pdf"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── global bounds ─────────────────────────────────────────────────────────────

def compute_global_bounds(all_metrics: pd.DataFrame) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for metric in METRICS_ALL:
        vals = all_metrics[metric].dropna().tolist()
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
    parser.add_argument("--models",  nargs="+", default=list(MODEL_METHOD.keys()))
    parser.add_argument("--metrics", nargs="+", default=METRICS_ALL)
    args = parser.parse_args()

    print("Loading metrics…")
    all_dfs = []
    for model in MODEL_METHOD:
        df = collect_metrics(model)
        df["model"] = model
        all_dfs.append(df)
    all_metrics = pd.concat(all_dfs, ignore_index=True)
    print(f"  {len(all_metrics)} rows collected")

    print("Computing global colour bounds…")
    bounds = compute_global_bounds(all_metrics)

    for model in args.models:
        if model not in MODEL_METHOD:
            print(f"  Skipping {model} (no in-processing method)")
            continue
        model_df = all_metrics[all_metrics["model"] == model]
        for metric in args.metrics:
            out = make_figure(model_df, metric, model, bounds)
            print(f"  Saved → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

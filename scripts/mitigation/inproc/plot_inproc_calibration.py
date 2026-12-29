"""
Calibration curves for in-processing fairness mitigation.

Same style as plots/ctrl/calibration/{model}.pdf:
  3 rows (datasets) × 2 cols (by Gender | by SES)
  Solid = No Mitigation, Dashed = ExpGrad or AdvDebias

Model routing:
  LR, XGB       : No Mitigation vs ExpGrad
  FT-Transformer: No Mitigation vs AdvDebias
  (TabPFN skipped)

Outputs:
  plots/ctrl/mitigation/inproc_calibration/{model}.pdf

Usage:
  uv run python scripts/mitigation/inproc/plot_inproc_calibration.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

_HERE    = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

from mitigation.inproc.config import PRED_ROOT, MITIGATED_PRED_ROOT  # type: ignore

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation" / "inproc_calibration"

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
MODEL_ACTUAL = {
    "lr":            "lr",
    "xgb":           "xgb",
    "fttransformer": "fttransformer",
    "lr_dp":         "lr",
    "xgb_dp":        "xgb",
    "lr_zafar":      "lr",
    # "lr_adv":        "lr",  # MUTED
}

MIN_CALIBRATION_SAMPLES = 20
N_BINS = 10

GENDER_COLORS = {"Male": "tab:orange", "Female": "tab:green"}
SES_COLORS    = {1: "tab:orange", 2: "tab:green", 3: "tab:red", 4: "tab:purple"}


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


def _draw_calib_line(
    ax: plt.Axes,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str,
    color: str,
    linestyle: str,
    marker: str,
) -> None:
    if len(y_true) < MIN_CALIBRATION_SAMPLES or len(np.unique(y_true)) < 2:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=N_BINS, strategy="quantile")
        except ValueError:
            return
    ax.plot(prob_pred, prob_true, color=color, linestyle=linestyle,
            marker=marker, markersize=4, markeredgecolor="none",
            linewidth=1.0, label=label)


def _panel_gender(ax, bl_df, ip_df, method_label, title):
    for gname, color in GENDER_COLORS.items():
        if bl_df is not None:
            mask = bl_df["Gender"].values == gname
            _draw_calib_line(ax, bl_df["y_true"].values[mask], bl_df["y_prob"].values[mask],
                             f"{gname} / No Mitigation", color, "-", "o")
        if ip_df is not None:
            mask = ip_df["Gender"].values == gname
            _draw_calib_line(ax, ip_df["y_true"].values[mask], ip_df["y_prob"].values[mask],
                             f"{gname} / {method_label}", color, "--", "s")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Perfect")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Mean predicted probability", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True)
    ax.tick_params(labelsize=7)


def _panel_ses(ax, bl_df, ip_df, method_label, title):
    has_ses = (bl_df is not None and "SES_orig" in bl_df.columns) or \
              (ip_df is not None and "SES_orig" in ip_df.columns)
    if not has_ses:
        ax.set_visible(False)
        return
    for level, color in SES_COLORS.items():
        if bl_df is not None and "SES_orig" in bl_df.columns:
            mask = bl_df["SES_orig"].values == level
            if mask.sum() > 0:
                _draw_calib_line(ax, bl_df["y_true"].values[mask], bl_df["y_prob"].values[mask],
                                 f"SES {level} / No Mitigation", color, "-", "o")
        if ip_df is not None and "SES_orig" in ip_df.columns:
            mask = ip_df["SES_orig"].values == level
            if mask.sum() > 0:
                _draw_calib_line(ax, ip_df["y_true"].values[mask], ip_df["y_prob"].values[mask],
                                 f"SES {level} / {method_label}", color, "--", "s")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Perfect")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Mean predicted probability", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True)
    ax.tick_params(labelsize=7)


def make_model_figure(model: str) -> Path | None:
    _, method_label = MODEL_METHOD[model]
    display = MODEL_DISPLAY.get(model, model.upper())
    fig, axes = plt.subplots(
        nrows=len(DATASET_ORDER), ncols=2,
        figsize=(12, 5 * len(DATASET_ORDER)), squeeze=False,
    )
    fig.suptitle(
        f"Calibration — {display}  (Unconfounded / latentMDD / latentMDD+SES)\n"
        f"Solid = No Mitigation  |  Dashed = {method_label}",
        fontsize=12,
    )

    any_loaded = False
    for row_idx, dataset in enumerate(DATASET_ORDER):
        bl_df = _load_baseline(model, dataset)
        ip_df = _load_inproc(model, dataset)
        if bl_df is None and ip_df is None:
            for c in range(2):
                axes[row_idx, c].set_visible(False)
            continue
        any_loaded = True
        ds_label = DATASET_DISPLAY.get(dataset, dataset)
        _panel_gender(axes[row_idx, 0], bl_df, ip_df, method_label, f"{ds_label} — Calibration by Gender")
        _panel_ses(   axes[row_idx, 1], bl_df, ip_df, method_label, f"{ds_label} — Calibration by SES")

    if not any_loaded:
        plt.close(fig)
        return None

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{model}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_METHOD.keys()))
    args = parser.parse_args()

    for model in args.models:
        if model not in MODEL_METHOD:
            print(f"  Skipping {model}")
            continue
        print(f"\n--- {MODEL_DISPLAY.get(model, model)} ---")
        out = make_model_figure(model)
        if out:
            print(f"  Saved → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

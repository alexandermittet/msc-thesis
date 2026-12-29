"""
Calibration curves for post-processing fairness mitigation.

Matches the style of plots/ctrl/calibration/{model}.pdf exactly:
  3 rows (datasets) × 2 cols (by Gender | by SES)
  marker="o", linewidth=1.0, dashed Perfect line, fontsize=7, grid

Each panel overlays No Mitigation (solid) vs Multicalib (dashed) for each subgroup.

Outputs:
  plots/ctrl/mitigation/calibration/{model}.pdf

Usage:
  uv run python scripts/mitigation/post/plot_mitigation_calibration.py
  uv run python scripts/mitigation/post/plot_mitigation_calibration.py --models lr xgb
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

from mitigation.post.config import MITIGATED_PRED_ROOT  # type: ignore

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation" / "calibration"

DATASET_ORDER = ["Unconfounded", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Unconfounded":  "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

MODELS_ALL = ["lr", "xgb", "tabpfn", "fttransformer"]
MODEL_DISPLAY = {
    "lr":            "LR",
    "xgb":           "XGBoost",
    "tabpfn":        "TabPFN",
    "fttransformer": "FT-Transformer",
}

MIN_CALIBRATION_SAMPLES = 20
N_BINS = 10

# Condition: (label, prob_col, linestyle, marker)
CONDITIONS = [
    ("No Mitigation", "y_prob_orig", "-",  "o"),
    ("Multicalib",    "y_prob",      "--", "s"),
]

# Subgroup colors — match default matplotlib cycle
GENDER_COLORS = {"Male": "tab:orange", "Female": "tab:green"}
SES_COLORS    = {1: "tab:orange", 2: "tab:green", 3: "tab:red", 4: "tab:purple"}


def _load_csv(model: str, dataset: str) -> pd.DataFrame | None:
    fname = f"{dataset}_{model}_multicalib_predictions.csv"
    path  = MITIGATED_PRED_ROOT / "post_multicalib" / model / fname
    if not path.is_file():
        print(f"  [SKIP] {path.name}")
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
            prob_true, prob_pred = calibration_curve(
                y_true, y_prob, n_bins=N_BINS, strategy="quantile"
            )
        except ValueError:
            return
    ax.plot(
        prob_pred, prob_true,
        color=color, linestyle=linestyle,
        marker=marker, markersize=4, markeredgecolor="none",
        linewidth=1.0, label=label,
    )


def panel_by_gender(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
) -> None:
    y_true_all = df["y_true"].values.astype(int)
    gender = df["Gender"].values

    for cond_label, prob_col, ls, mk in CONDITIONS:
        if prob_col not in df.columns:
            continue
        y_prob_all = df[prob_col].values.astype(float)
        for gname, color in GENDER_COLORS.items():
            mask = gender == gname
            label = f"{gname} / {cond_label}"
            _draw_calib_line(ax, y_true_all[mask], y_prob_all[mask], label, color, ls, mk)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Perfect")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Mean predicted probability", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True)
    ax.tick_params(labelsize=7)


def panel_by_ses(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
) -> None:
    if "SES_orig" not in df.columns:
        ax.set_visible(False)
        return

    y_true_all = df["y_true"].values.astype(int)
    ses = df["SES_orig"].values

    for cond_label, prob_col, ls, mk in CONDITIONS:
        if prob_col not in df.columns:
            continue
        y_prob_all = df[prob_col].values.astype(float)
        for level, color in SES_COLORS.items():
            mask = ses == level
            if mask.sum() == 0:
                continue
            label = f"SES {level} / {cond_label}"
            _draw_calib_line(ax, y_true_all[mask], y_prob_all[mask], label, color, ls, mk)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Perfect")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Mean predicted probability", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True)
    ax.tick_params(labelsize=7)


def make_model_figure(model: str) -> Path | None:
    display = MODEL_DISPLAY.get(model, model.upper())
    fig, axes = plt.subplots(
        nrows=len(DATASET_ORDER),
        ncols=2,
        figsize=(12, 5 * len(DATASET_ORDER)),
        squeeze=False,
    )
    fig.suptitle(
        f"Calibration — {display}  (Unconfounded / latentMDD / latentMDD+SES)\n"
        "Solid = No Mitigation  |  Dashed = Multicalib",
        fontsize=12,
    )

    any_loaded = False
    for row_idx, dataset in enumerate(DATASET_ORDER):
        df = _load_csv(model, dataset)
        if df is None:
            for c in range(2):
                axes[row_idx, c].set_visible(False)
            continue
        any_loaded = True
        ds_label = DATASET_DISPLAY.get(dataset, dataset)
        panel_by_gender(axes[row_idx, 0], df, f"{ds_label} — Calibration by Gender")
        panel_by_ses(   axes[row_idx, 1], df, f"{ds_label} — Calibration by SES")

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
    parser.add_argument("--models", nargs="+", default=MODELS_ALL)
    args = parser.parse_args()

    for model in args.models:
        print(f"\n--- {MODEL_DISPLAY.get(model, model)} ---")
        out = make_model_figure(model)
        if out:
            print(f"  Saved → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

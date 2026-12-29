"""
Calibration curves for deep models (TabPFN, FT-Transformer) on controlled datasets.

Reads prediction CSVs saved by train_ctrl_tabpfn.py / train_ctrl_fttransformer.py.
Generates one figure per model with a 3×2 grid:
  rows    : Unconfounded / latentMDD / latentMDD+SES datasets
  columns : Calibration by Gender | Calibration by SES

Outputs:
  plots/ctrl/calibration/tabpfn.pdf
  plots/ctrl/calibration/fttransformer.pdf

Usage:
  python scripts/plots/plot_ctrl_deep_roc_calibration.py
  python scripts/plots/plot_ctrl_deep_roc_calibration.py --models tabpfn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


from config import PROJECT_ROOT, CTRL_PLOTS_DIR, PRED_ROOT

OUT_DIR = CTRL_PLOTS_DIR / "calibration"

DATASETS = ["Original", "latentMDD", "latentMDD+SES"]

DATASET_DISPLAY = {
    "Original":      "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

MODEL_DISPLAY = {
    "tabpfn":        "TabPFN",
    "fttransformer": "FT-Transformer",
}

MIN_CALIBRATION_SAMPLES = 20   # lower than melanie's 50 — cope with smaller smoke-test sets


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_predictions(model_name: str, label: str, pred_root: Path) -> pd.DataFrame | None:
    path = pred_root / model_name / f"{label}_{model_name}_predictions.csv"
    if not path.is_file():
        print(f"  [SKIP] predictions not found: {path}")
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


# ---------------------------------------------------------------------------
# Mask builders
# ---------------------------------------------------------------------------

def build_gender_masks(pred_df: pd.DataFrame) -> dict[str, np.ndarray]:
    gender = pred_df["Gender"].astype(str).str.strip()
    return {
        "All":    np.ones(len(pred_df), dtype=bool),
        "Male":   gender.str.lower().str.startswith("m").to_numpy(),
        "Female": gender.str.lower().str.startswith("f").to_numpy(),
    }


def build_ses_masks(pred_df: pd.DataFrame) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {"All": np.ones(len(pred_df), dtype=bool)}
    if "SES_orig" not in pred_df.columns:
        return masks
    ses_vals = pd.to_numeric(pred_df["SES_orig"], errors="coerce")
    for level in sorted(ses_vals.dropna().unique()):
        level_int = int(level)
        masks[f"SES {level_int}"] = (ses_vals == level).to_numpy()
    return masks


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------

def panel_calibration_by_group(
    ax: plt.Axes,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    masks: dict[str, np.ndarray],
    title: str,
) -> None:
    for label, mask in masks.items():
        if mask.sum() >= MIN_CALIBRATION_SAMPLES and len(np.unique(y_true[mask])) > 1:
            try:
                prob_true, prob_pred = calibration_curve(
                    y_true[mask], y_prob[mask], n_bins=10, strategy="quantile"
                )
                ax.plot(prob_pred, prob_true, marker="o", label=label, linewidth=1.0, markeredgecolor="none")
            except ValueError:
                pass
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect", linewidth=1)
    ax.set_title(title, fontsize=9, fontweight="normal")
    ax.set_xlabel("Mean predicted prob.", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.legend(fontsize=7)
    ax.grid(True)


# ---------------------------------------------------------------------------
# Per-model figure
# ---------------------------------------------------------------------------

def _load_params_note(model_name: str, pred_root: Path) -> str:
    """Read params.json sidecar and format as a one-line annotation string."""
    params_path = pred_root / model_name / "params.json"
    if not params_path.is_file():
        return ""
    with open(params_path) as f:
        p = json.load(f)

    display = MODEL_DISPLAY.get(model_name, model_name)
    if model_name == "tabpfn":
        return (
            f"{display} | max_train_rows={p.get('max_train_rows')}  "
            f"n_ensemble={p.get('n_ensemble_configurations')}  "
            f"model_version={p.get('model_version')}  "
            f"seed={p.get('seed')}"
        )
    else:
        return (
            f"{display} | max_train_rows={p.get('max_train_rows')}  "
            f"epochs={p.get('epochs')}  batch_size={p.get('batch_size')}  "
            f"lr={p.get('lr')}  d_token={p.get('d_token')}  "
            f"n_layers={p.get('n_layers')}  n_heads={p.get('n_heads')}  "
            f"patience={p.get('patience')}  seed={p.get('seed')}"
        )


def make_model_figure(model_name: str, pred_root: Path, out_dir: Path) -> Path | None:
    display_name = MODEL_DISPLAY.get(model_name, model_name.upper())

    fig, axes = plt.subplots(
        nrows=len(DATASETS),
        ncols=2,
        figsize=(12, 5 * len(DATASETS)),
        squeeze=False,
    )
    fig.suptitle(
        f"Calibration curves — {display_name}   (Unconfounded / latentMDD / latentMDD+SES datasets)",
        fontsize=14, fontweight="normal",
    )

    any_loaded = False
    for row_idx, label in enumerate(DATASETS):
        pred_df = load_predictions(model_name, label, pred_root)
        if pred_df is None:
            for col_idx in range(2):
                axes[row_idx, col_idx].set_visible(False)
            continue

        any_loaded = True
        y_true = pred_df["y_true"].to_numpy().astype(int)
        y_prob = pred_df["y_prob"].to_numpy().astype(float)

        gender_masks = build_gender_masks(pred_df)
        ses_masks    = build_ses_masks(pred_df)

        disp_label = DATASET_DISPLAY.get(label, label)
        panel_calibration_by_group(
            axes[row_idx, 0], y_true, y_prob, gender_masks,
            f"{disp_label} — Calibration by Gender",
        )
        panel_calibration_by_group(
            axes[row_idx, 1], y_true, y_prob, ses_masks,
            f"{disp_label} — Calibration by SES",
        )

    if not any_loaded:
        plt.close(fig)
        print(f"  No prediction files found for {model_name} — skipping figure.")
        return None

    fig.tight_layout()

    note = _load_params_note(model_name, pred_root)
    if note:
        fig.text(
            0.5, -0.01, note,
            ha="center", va="top", fontsize=8,
            style="italic", color="#444444",
            transform=fig.transFigure,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{model_name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Generate ROC+calibration plots for deep OAB models.")
    p.add_argument("--models",    nargs="+", default=["tabpfn", "fttransformer"],
                   help="Model names to plot.")
    p.add_argument("--pred-root", type=str, default=str(PRED_ROOT),
                   help="Root directory containing per-model prediction subdirs.")
    p.add_argument("--out-dir",   type=str, default=str(OUT_DIR))
    args = p.parse_args()

    pred_root = Path(args.pred_root)
    out_dir   = Path(args.out_dir)

    for model_name in args.models:
        print(f"\n--- {MODEL_DISPLAY.get(model_name, model_name)} ---")
        out = make_model_figure(model_name, pred_root, out_dir)
        if out is not None:
            print(f"Saved → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

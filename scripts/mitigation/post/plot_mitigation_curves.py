"""
Before/after curve plots for post-processing fairness mitigation.

For each model, generates a figure with:
  rows    : 3 datasets (Unconfounded / latentMDD / latentMDD+SES)
  columns : AUROC curve | AUPRG curve | Calibration curve (ECE) | EUR bar chart

Each curve panel shows one line per (method × gender) combination:
  - Solid  = Male,   Dashed = Female
  - Colors = No Mitigation / EqOdds / CalEqOdds / Multicalib

Calibration style matches plots/ctrl/calibration/ (quantile bins, marker="o").

Outputs:
  plots/ctrl/mitigation/mitigation_curves_{model}.pdf

Usage:
  uv run python scripts/mitigation/post/plot_mitigation_curves.py
  uv run python scripts/mitigation/post/plot_mitigation_curves.py --models lr xgb
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

_HERE    = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS / "fairness.old"))

from mitigation.post.config import PRED_ROOT, MITIGATED_PRED_ROOT  # type: ignore
from fairness_metrics_common import eur_score_safe  # type: ignore

PROJECT_ROOT = MITIGATED_PRED_ROOT.parent.parent
OUT_DIR      = PROJECT_ROOT / "plots" / "ctrl" / "mitigation"

# ── constants ─────────────────────────────────────────────────────────────────
DATASET_ORDER = ["Original", "latentMDD", "latentMDD+SES"]
DATASET_DISPLAY = {
    "Original":      "Unconfounded",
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

# Ordered list of (key, display_label, directory_name, prob_col_in_csv)
# For the mitigated methods the file contains both y_prob (mitigated) and y_prob_orig (baseline).
# We load the mitigated file for every method; "Baseline" reads y_prob_orig from the first method's file.
METHODS = [
    ("baseline",    "No Mitigation", "post_eq_odds",     "y_prob_orig"),
    ("eq_odds",     "EqOdds",        "post_eq_odds",     "y_prob"),
    ("cal_eq_odds", "CalEqOdds",     "post_cal_eq_odds", "y_prob"),
    ("multicalib",  "Multicalib",    "post_multicalib",  "y_prob"),
]
METHOD_FNAME = {
    "post_eq_odds":     "eq_odds",
    "post_cal_eq_odds": "cal_eq_odds",
    "post_multicalib":  "multicalib",
}

# Visual encoding
METHOD_COLORS = {
    "baseline":    "#555555",   # grey
    "eq_odds":     "#1f77b4",   # blue
    "cal_eq_odds": "#ff7f0e",   # orange
    "multicalib":  "#2ca02c",   # green
}
GENDER_STYLES = {
    "Male":   {"linestyle": "-",  "marker": "o"},
    "Female": {"linestyle": "--", "marker": "s"},
}
MIN_SAMPLES = 20

METRICS_ORDER = ["AUROC", "AUPRG", "ECE", "EUR"]
METRIC_TITLES = {
    "AUROC": "ROC Curve",
    "AUPRG": "PR-Gain Curve",
    "ECE":   "Calibration Curve",
    "EUR":   "EUR (higher = fairer)",
}


# ── data loading ──────────────────────────────────────────────────────────────

def _load_mitigated(method_dir: str, model: str, dataset: str) -> pd.DataFrame | None:
    method_fname = METHOD_FNAME[method_dir]
    fname = f"{dataset}_{model}_{method_fname}_predictions.csv"
    path  = MITIGATED_PRED_ROOT / method_dir / model / fname
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "SES_oab_orig" in df.columns and "SES_orig" not in df.columns:
        df = df.rename(columns={"SES_oab_orig": "SES_orig"})
    return df


def load_all_predictions(model: str, dataset: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Returns {method_key: (y_true, y_prob)} for each method + baseline,
    plus 'gender' and 'ses' arrays from the first available file.
    """
    # We use the eq_odds file as the anchor for baseline (y_prob_orig) and gender/ses
    anchor = _load_mitigated("post_eq_odds", model, dataset)
    if anchor is None:
        return {}

    gender = anchor["Gender"].values
    y_true = anchor["y_true"].values.astype(int)

    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    results["baseline"] = (y_true, anchor["y_prob_orig"].values.astype(float), gender)

    for key, _, method_dir, prob_col in METHODS[1:]:  # skip baseline
        df = _load_mitigated(method_dir, model, dataset)
        if df is None:
            continue
        results[key] = (df["y_true"].values.astype(int), df[prob_col].values.astype(float), df["Gender"].values)

    return results


# ── curve computation ─────────────────────────────────────────────────────────

def _roc(y_true: np.ndarray, y_prob: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fpr, tpr, _ = roc_curve(y_true, y_prob)
    return fpr, tpr


def _prg(y_true: np.ndarray, y_prob: np.ndarray):
    prev = float(np.mean(y_true == 1))
    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pg = (precision[:-1] - prev) / ((1 - prev) * precision[:-1])
        rg = (recall[:-1]    - prev) / ((1 - prev) * recall[:-1])
    msk = np.isfinite(pg) & np.isfinite(rg) & (rg >= 0) & (rg <= 1)
    if msk.sum() < 2:
        return None, None
    order = np.argsort(rg[msk])
    return rg[msk][order], pg[msk][order]


def _calib(y_true: np.ndarray, y_prob: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return None, None
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
        return prob_pred, prob_true
    except ValueError:
        return None, None


def _eur(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eur_score_safe(y_true, y_prob, group_mask=mask)


# ── panel drawing ─────────────────────────────────────────────────────────────

def _draw_roc(ax: plt.Axes, preds: dict, title: str) -> None:
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    for key, display, _, _ in METHODS:
        if key not in preds:
            continue
        y_true, y_prob, gender = preds[key]
        color = METHOD_COLORS[key]
        for gname, gstyle in GENDER_STYLES.items():
            mask = gender == ("Male" if gname == "Male" else "Female")
            yt, yp = y_true[mask], y_prob[mask]
            if len(yt) < MIN_SAMPLES or len(np.unique(yt)) < 2:
                continue
            fpr, tpr = _roc(yt, yp)
            ax.plot(fpr, tpr, color=color, lw=1.0,
                    linestyle=gstyle["linestyle"],
                    label=f"{display} / {gname}")
    ax.set_xlabel("FPR", fontsize=7)
    ax.set_ylabel("TPR", fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.4)


def _draw_prg(ax: plt.Axes, preds: dict, title: str) -> None:
    ax.axhline(0, color="k", lw=0.8, linestyle="--", label="Baseline")
    for key, display, _, _ in METHODS:
        if key not in preds:
            continue
        y_true, y_prob, gender = preds[key]
        color = METHOD_COLORS[key]
        for gname, gstyle in GENDER_STYLES.items():
            mask = gender == ("Male" if gname == "Male" else "Female")
            yt, yp = y_true[mask], y_prob[mask]
            if len(yt) < MIN_SAMPLES or len(np.unique(yt)) < 2:
                continue
            rg, pg = _prg(yt, yp)
            if rg is None:
                continue
            ax.plot(rg, pg, color=color, lw=1.0,
                    linestyle=gstyle["linestyle"],
                    label=f"{display} / {gname}")
    ax.set_xlabel("Recall Gain", fontsize=7)
    ax.set_ylabel("Precision Gain", fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.4)


def _draw_calib(ax: plt.Axes, preds: dict, title: str) -> None:
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect")
    for key, display, _, _ in METHODS:
        if key not in preds:
            continue
        y_true, y_prob, gender = preds[key]
        color = METHOD_COLORS[key]
        for gname, gstyle in GENDER_STYLES.items():
            mask = gender == ("Male" if gname == "Male" else "Female")
            yt, yp = y_true[mask], y_prob[mask]
            if len(yt) < MIN_SAMPLES or len(np.unique(yt)) < 2:
                continue
            prob_pred, prob_true = _calib(yt, yp)
            if prob_pred is None:
                continue
            ax.plot(prob_pred, prob_true, color=color, lw=1.0,
                    marker=gstyle["marker"], markersize=3, markeredgecolor="none",
                    linestyle=gstyle["linestyle"],
                    label=f"{display} / {gname}")
    ax.set_xlabel("Mean predicted prob.", fontsize=7)
    ax.set_ylabel("Fraction of positives", fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.4)


def _draw_eur(ax: plt.Axes, preds: dict, title: str) -> None:
    genders = ["Male", "Female"]
    n_methods = len(METHODS)
    x = np.arange(len(genders))
    width = 0.18
    offsets = np.linspace(-(n_methods - 1) / 2, (n_methods - 1) / 2, n_methods) * width

    for i, (key, display, _, _) in enumerate(METHODS):
        if key not in preds:
            continue
        y_true, y_prob, gender = preds[key]
        vals = []
        for gname in genders:
            mask = gender == ("Male" if gname == "Male" else "Female")
            v = _eur(y_true, y_prob, mask)
            vals.append(v if v is not None and np.isfinite(v) else 0.0)
        color = METHOD_COLORS[key]
        ax.bar(x + offsets[i], vals, width, color=color, label=display, alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(genders, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("EUR", fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)
    ax.grid(True, axis="y", alpha=0.4)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))


# ── per-model figure ──────────────────────────────────────────────────────────

def make_model_figure(model: str) -> Path | None:
    display = MODEL_DISPLAY.get(model, model.upper())
    fig, axes = plt.subplots(
        nrows=len(DATASET_ORDER),
        ncols=4,
        figsize=(18, 4.5 * len(DATASET_ORDER)),
        squeeze=False,
    )

    any_data = False
    for row_idx, dataset in enumerate(DATASET_ORDER):
        preds = load_all_predictions(model, dataset)
        if not preds:
            for ax in axes[row_idx]:
                ax.set_visible(False)
            continue
        any_data = True

        ds_label = DATASET_DISPLAY.get(dataset, dataset)

        _draw_roc(  axes[row_idx, 0], preds, f"{ds_label} — ROC Curve")
        _draw_prg(  axes[row_idx, 1], preds, f"{ds_label} — PR-Gain Curve")
        _draw_calib(axes[row_idx, 2], preds, f"{ds_label} — Calibration Curve")
        _draw_eur(  axes[row_idx, 3], preds, f"{ds_label} — EUR")

    if not any_data:
        plt.close(fig)
        print(f"  No data found for {model} — skipping.")
        return None

    # Legend from first visible axes (only axes 0,0 since all panels share encoding)
    handles, labels = [], []
    for ax in axes.flat:
        if ax.get_visible():
            h, l = ax.get_legend_handles_labels()
            for hh, ll in zip(h, l):
                if ll not in labels:
                    handles.append(hh)
                    labels.append(ll)
            break
    fig.legend(handles, labels, loc="lower center", ncol=6,
               fontsize=7, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    # Column headers
    col_titles = ["AUROC Curve", "AUPRG Curve", "Calibration (ECE)", "EUR"]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(f"{axes[0,c].get_title()}", fontsize=8)

    fig.suptitle(
        f"Post-processing mitigation curves — {display}\n"
        "Solid = Male  |  Dashed = Female  |  Colors = method",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"mitigation_curves_{model}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS_ALL)
    args = parser.parse_args()

    for model in args.models:
        print(f"\n--- {MODEL_DISPLAY.get(model, model)} ---")
        make_model_figure(model)

    print("\nDone.")


if __name__ == "__main__":
    main()

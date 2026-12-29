"""
Dataset latentMDD+SES methodology figure — two-panel:

Left panel:  Financial Stress distribution with cutoff c=3 showing how SES1/SES2 are assigned.
Right panel: KDE of predicted depression probability (from LR) for SES1 and SES2 — the
             overlapping bell curves that result from the group construction.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.special import logit as logit_fn
from scipy.stats import gaussian_kde

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OAB_DIR = PROJECT_ROOT / "data" / "ctrl_datasets"
PRED_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "lr"
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl"

SES1_COLOR = "#d6604d"   # red-orange — SES1 (high FS, higher depression risk)
SES2_COLOR = "#4393c3"   # teal-blue  — SES2 (low FS,  lower depression risk)
CURVE_LW = 2.4
FILL_ALPHA = 0.18
GRID_ALPHA = 0.25


def make_plot_b_methodology() -> Path:
    meta = json.loads((OAB_DIR / "Student_Depression_latentMDD_SES_ctrl.json").read_text())
    c = meta["ses_cutoff"]["c"]                    # = 3.0
    axis_col = meta["ses_cutoff"]["ses_axis_column"]  # "Financial Stress"

    df = pd.read_csv(OAB_DIR / "Student_Depression_latentMDD_SES_ctrl.csv")
    preds = pd.read_csv(PRED_DIR / "latentMDD_SES_lr_predictions.csv")

    ses1_mask = df["SES"] == 1
    ses2_mask = df["SES"] == 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Left panel: Financial Stress distribution with cutoff ─────────────────
    ax = axes[0]

    fs_values = sorted(df[axis_col].dropna().unique())
    total = len(df)

    for v in fs_values:
        is_ses1 = v >= c
        color = SES1_COLOR if is_ses1 else SES2_COLOR
        count = (df[axis_col] == v).sum()
        ax.bar(v, count / total, width=0.6, color=color,
               alpha=0.75, edgecolor="white", linewidth=0.8)

    ax.axvline(c - 0.5, color="black", lw=1.6, linestyle="--",
               label=f"Cutoff $c = {c:.0f}$", zorder=5)

    ax.set_xlabel("Financial Stress score", fontsize=11)
    ax.set_ylabel("Proportion of dataset", fontsize=11)
    ax.set_xticks(fs_values)
    ax.set_title("SES group assignment via Financial Stress cutoff", fontsize=11, pad=8)
    ax.grid(True, alpha=GRID_ALPHA, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    patch_ses1 = mpatches.Patch(color=SES1_COLOR, alpha=0.75, label="SES 1  (FS $\\geq$ 3)")
    patch_ses2 = mpatches.Patch(color=SES2_COLOR, alpha=0.75, label="SES 2  (FS $<$ 3)")
    cutoff_line = plt.Line2D([0], [0], color="black", lw=1.6,
                             linestyle="--", label=f"Cutoff $c = {c:.0f}$")
    ax.legend(handles=[patch_ses2, patch_ses1, cutoff_line],
              fontsize=9, framealpha=0.88, loc="upper left")


    # ── Right panel: KDE of predicted depression probability ──────────────────
    ax = axes[1]

    ses1_probs = preds[preds["SES_orig"] == 1]["y_prob"].values
    ses2_probs = preds[preds["SES_orig"] == 2]["y_prob"].values

    # Convert to log-odds (logit) — LR operates in this space, giving approx.
    # Gaussian distributions that overlap like the two groups actually do.
    eps = 1e-4
    s1_logit = logit_fn(np.clip(ses1_probs, eps, 1 - eps))
    s2_logit = logit_fn(np.clip(ses2_probs, eps, 1 - eps))

    x_lo = min(s1_logit.min(), s2_logit.min()) - 0.5
    x_hi = max(s1_logit.max(), s2_logit.max()) + 0.5
    x = np.linspace(x_lo, x_hi, 600)

    kde1 = gaussian_kde(s1_logit, bw_method=0.20)
    kde2 = gaussian_kde(s2_logit, bw_method=0.20)
    y1, y2 = kde1(x), kde2(x)

    ax.fill_between(x, y1, alpha=FILL_ALPHA, color=SES1_COLOR, linewidth=0)
    ax.fill_between(x, y2, alpha=FILL_ALPHA, color=SES2_COLOR, linewidth=0)
    ax.plot(x, y1, color=SES1_COLOR, lw=CURVE_LW,
            label=f"SES 1  ($\\bar{{p}}_{{dep}}$ = {ses1_probs.mean():.0%})")
    ax.plot(x, y2, color=SES2_COLOR, lw=CURVE_LW,
            label=f"SES 2  ($\\bar{{p}}_{{dep}}$ = {ses2_probs.mean():.0%})")

    # Mark the group means
    for logit_data, color in [(s1_logit, SES1_COLOR), (s2_logit, SES2_COLOR)]:
        m = logit_data.mean()
        ax.axvline(m, color=color, lw=1.0, linestyle=":", alpha=0.7)

    ax.set_xlabel("Log-odds of depression (linear predictor)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Resulting depression risk distributions per SES group", fontsize=11, pad=8)
    ax.legend(fontsize=9, framealpha=0.88)
    ax.grid(True, alpha=GRID_ALPHA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Overall ───────────────────────────────────────────────────────────────
    fig.suptitle(
        "Dataset latentMDD+SES — SES group construction and its effect on depression risk",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "plot_ProxyNoise_methodology.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    # muted — plot_ProxyNoise_methodology.png is not used in the thesis
    # out = make_plot_b_methodology()
    # print(f"Saved: {out}")
    pass

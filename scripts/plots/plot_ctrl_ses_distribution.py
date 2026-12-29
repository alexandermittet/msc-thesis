"""
Single-panel figure for the methodology section:
  Proportion of SES groups (1–4) within each Depression class (0/1)

The near-uniform ~25% per group confirms that SES is orthogonal to
MDD by construction (row-position quartile assignment).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CTRL_PLOTS_DIR, DATA_DIR

OUT_DIR = CTRL_PLOTS_DIR / "methodology"

SES_COLORS = ["#4393c3", "#92c5de", "#f4a582", "#d6604d"]
SES_LABELS = ["SES 1", "SES 2", "SES 3", "SES 4"]


def stacked_proportions(ax: plt.Axes, df: pd.DataFrame, group_col: str, group_labels: list[str]) -> None:
    groups = sorted(df[group_col].dropna().unique())
    proportions = []
    for g in groups:
        sub = df[df[group_col] == g]
        counts = sub["SES"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
        proportions.append(counts.values / counts.sum())

    proportions = np.array(proportions)  # shape (n_groups, 4)
    x = np.arange(len(groups))
    bar_width = 0.4

    bottoms = np.zeros(len(groups))
    for i, (color, label) in enumerate(zip(SES_COLORS, SES_LABELS)):
        ax.bar(x, proportions[:, i], bar_width, bottom=bottoms, color=color, label=label, edgecolor="white", linewidth=0.5)
        bottoms += proportions[:, i]

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10)
    ax.axhline(0.25, color="grey", lw=0.8, ls="--", alpha=0.5)
    ax.axhline(0.5,  color="grey", lw=0.8, ls="--", alpha=0.5)
    ax.axhline(0.75, color="grey", lw=0.8, ls="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> Path:
    df = pd.read_csv(DATA_DIR / "Student_Depression_Unconfounded_ctrl.csv")

    fig, ax = plt.subplots(figsize=(4.5, 4))

    stacked_proportions(
        ax, df, "Depression",
        ["Not depressed\n(MDD = 0)", "Depressed\n(MDD = 1)"],
    )
    ax.set_xlabel("Depression status", fontsize=11)
    ax.set_ylabel("Within-class proportion", fontsize=11)
    ax.set_title("SES distribution by MDD status", fontsize=11)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SES_COLORS]
    fig.legend(handles, SES_LABELS, loc="lower center", ncol=4, fontsize=9,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout(rect=[0, 0.08, 1, 1])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ses_distribution.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    return out


if __name__ == "__main__":
    main()

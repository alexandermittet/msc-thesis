"""
Two distribution plots for the controlled simulation:

Plot 1 — Dataset latentMDD (+ Unconfounded for reference)
  Bell curves for men and women on height_cm; overlapping area skraveret (cross-hatched).
  Two panels: Unconfounded (full overlap), then latentMDD (shifted means).

Plot 2 — Dataset Proxy+Noise (cutoff)
  Grouped bar chart of SES_score (1-4, derived from Financial Stress — independent of height_cm)
  for men and women, with the data-generation cutoff c drawn as a vertical line;
  bars to the left/right shaded to indicate SES2/SES1 assignment.

Both plots read their parameters from the JSON sidecars; no hard-coded tuning needed.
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

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OAB_DIR = PROJECT_ROOT / "data" / "ctrl_datasets"
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl"

MALE_COLOR = "#2166ac"
FEMALE_COLOR = "#d6604d"
OVERLAP_ALPHA = 0.22
CURVE_LW = 2.5
X_PAD = 0.8


def norm_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def overlap_fill(ax, x, pdf_a, pdf_b, color_a, color_b, alpha=OVERLAP_ALPHA):
    """Shade the two individual distributions lightly."""
    ax.fill_between(x, pdf_a, alpha=alpha, color=color_a, linewidth=0)
    ax.fill_between(x, pdf_b, alpha=alpha, color=color_b, linewidth=0)


def load_meta(label: str) -> dict:
    path = OAB_DIR / f"Student_Depression_{label}_ctrl.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_plot_a() -> Path:
    """latentMDD Gaussian overlap plot — two panels (Unconfounded vs latentMDD)."""
    meta_o = load_meta("Original")
    meta_a = load_meta("latentMDD")

    # Unconfounded has no height_cm column; show a hypothetical "no-gap" reference
    # where both genders share the same mean (population average) with latentMDD stds.
    la_a = meta_a["height_cm"]
    ms_ref = la_a.get("male_std", 7.0)
    fs_ref = la_a.get("female_std", 7.0)
    avg_mean = (la_a.get("male_mean", 175.0) + la_a.get("female_mean", 162.0)) / 2.0
    mm_o, fm_o = avg_mean, avg_mean
    ms_o, fs_o = ms_ref, fs_ref

    mm_a = la_a["male_mean"]
    fm_a = la_a["female_mean"]
    ms_a = la_a["male_std"]
    fs_a = la_a["female_std"]

    x_min = min(mm_o - 3.0 * ms_o, fm_o - 3.0 * fs_o, mm_a - 3.0 * ms_a, fm_a - 3.0 * fs_a) - X_PAD
    x_max = max(mm_o + 3.0 * ms_o, fm_o + 3.0 * fs_o, mm_a + 3.0 * ms_a, fm_a + 3.0 * fs_a) + X_PAD
    x = np.linspace(x_min, x_max, 1200)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, (mm, ms, fm, fs, title) in zip(
        axes,
        [
            (mm_o, ms_o, fm_o, fs_o, "Unconfounded (no bias injected)"),
            (mm_a, ms_a, fm_a, fs_a, "latentMDD (bias injected)"),
        ],
    ):
        pdf_m = norm_pdf(x, mm, ms)
        pdf_f = norm_pdf(x, fm, fs)

        overlap_fill(ax, x, pdf_m, pdf_f, MALE_COLOR, FEMALE_COLOR)

        ax.plot(x, pdf_m, color=MALE_COLOR, lw=CURVE_LW, label="Men")
        ax.plot(x, pdf_f, color=FEMALE_COLOR, lw=CURVE_LW, label="Women")

        ax.set_xlabel("Simulated height (cm)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(title, fontsize=12, pad=8)
        ax.legend(fontsize=9, framealpha=0.85)
        ax.set_xlim(x_min, x_max)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Gender distributions of simulated height (Unconfounded vs latentMDD)",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "plot_latentMDD_gaussian_overlap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    # muted — plot_latentMDD_gaussian_overlap.png is not used in the thesis
    # out_a = make_plot_a()
    # print(f"Saved: {out_a}")
    pass

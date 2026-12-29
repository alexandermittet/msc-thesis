"""
Methodology figure for the latentMDD confounder:
  Two panels (Men / Women), each showing two Gaussian curves:
    - Non-depressed: N(gender_mean, gender_std)
    - Depressed:     N(gender_mean + beta_dep, gender_std)

Draws theoretical curves from the JSON sidecar so the figure is exact
and reproducible without depending on sample noise.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CTRL_PLOTS_DIR, DATA_DIR

OUT_DIR = CTRL_PLOTS_DIR / "methodology"

MALE_COLOR   = "#2166ac"
FEMALE_COLOR = "#b2182b"
CURVE_LW = 2.2
X_PAD = 4.0


def norm_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def draw_panel(ax: plt.Axes, base_mean: float, std: float, beta: float, color: str, gender: str) -> None:
    dep_mean  = base_mean + beta
    x = np.linspace(base_mean - 4 * std - X_PAD, dep_mean + 4 * std + X_PAD, 1200)

    pdf_nd = norm_pdf(x, base_mean, std)
    pdf_d  = norm_pdf(x, dep_mean,  std)

    ax.fill_between(x, pdf_nd, alpha=0.15, color=color, linewidth=0)
    ax.fill_between(x, pdf_d,  alpha=0.15, color=color, linewidth=0)

    ax.plot(x, pdf_nd, color=color, lw=CURVE_LW, ls="--",  label="Non-depressed")
    ax.plot(x, pdf_d,  color=color, lw=CURVE_LW, ls="-",   label="Depressed")

    # Annotate the shift with a measurement line (horizontal bar + tick ends + label)
    y_peak = norm_pdf(np.array([base_mean]), base_mean, std)[0]
    y_ann = y_peak * 0.52
    tick = y_peak * 0.025
    mid = (base_mean + dep_mean) / 2
    ax.plot([base_mean, dep_mean], [y_ann, y_ann], color="black", lw=1.4)
    ax.plot([base_mean, base_mean], [y_ann - tick, y_ann + tick], color="black", lw=1.4)
    ax.plot([dep_mean,  dep_mean],  [y_ann - tick, y_ann + tick], color="black", lw=1.4)
    ax.text(mid, y_ann + tick * 1.8, f"+{beta:.0f} cm",
            ha="center", va="bottom", fontsize=9, color="black")

    ax.set_xlabel("Simulated height (cm)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(gender, fontsize=12)
    ax.legend(fontsize=9, framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.2)


def main() -> Path:
    sidecar = json.loads(
        (DATA_DIR / "Student_Depression_latentMDD_ctrl.json").read_text(encoding="utf-8")
    )
    h = sidecar["height_cm"]
    male_mean   = h["male_mean"]
    female_mean = h["female_mean"]
    male_std    = h["male_std"]
    female_std  = h["female_std"]
    beta        = h["beta_dep"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    draw_panel(axes[0], male_mean,   male_std,   beta, MALE_COLOR,   "Men")
    draw_panel(axes[1], female_mean, female_std, beta, FEMALE_COLOR, "Women")

    fig.suptitle(
        "latentMDD: simulated height distributions by depression status",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "latentMDD_distributions.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    return out


if __name__ == "__main__":
    main()

"""
Render the height-confounder (latentMDD) generative equation as a standalone
LaTeX-typeset PNG, for quick visual inspection.

Equation matches tex/msc.tex (the latentMDD dataset description):
    height_cm = mu_gender + sigma_gender * N(0,1) + beta_dep * Depression
with mu_male=175, mu_female=160, sigma_male=sigma_female=7, beta_dep=5.

Output: plots/ctrl/methodology/height_confounder_math.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl" / "methodology"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
})

EQUATION = (
    r"$\texttt{height\_cm} = \mu_{\text{gender}} + \sigma_{\text{gender}} \cdot "
    r"\mathcal{N}(0,1) + \beta_{\text{dep}} \cdot \text{Depression}_{[0,1]}$"
)

PARAMS = (
    r"$\mu_{\text{male}} = 175\,\text{cm}, \quad "
    r"\mu_{\text{female}} = 160\,\text{cm}, \quad "
    r"\sigma_{\text{male}} = \sigma_{\text{female}} = 7\,\text{cm}, \quad "
    r"\beta_{\text{dep}} = 5\,\text{cm}$"
)

CONFOUND_PATH = (
    r"Gender $\rightarrow$ height\_cm $\rightarrow$ Depression"
)


def main():
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.axis("off")

    ax.text(0.5, 0.78, EQUATION, fontsize=17, ha="center", va="center")
    ax.text(0.5, 0.46, PARAMS, fontsize=13, ha="center", va="center")
    ax.text(0.5, 0.14, CONFOUND_PATH, fontsize=14, ha="center", va="center",
            color="#b2182b")

    out_path = OUT_DIR / "height_confounder_math.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    main()

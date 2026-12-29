"""
DRAFT figure for the MSc defence: the math behind the gradient reversal layer (GRL)
and the adversarial debiasing objective for the FT-Transformer.

Companion to draft_advdebias_fttransformer_diagram.py (the architecture sketch);
this one is purely the equations, meant to be redrawn/typeset manually afterwards.

Output: plots/ctrl/methodology/draft_advdebias_math.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl" / "methodology"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_COLOR = "#4393c3"   # blue - main task (Depression)
ADV_COLOR  = "#d6604d"   # red  - adversary (Gender)
GRL_COLOR  = "#b2182b"   # darker red - GRL / gradient
TEXT_DARK  = "#222222"


def panel(ax, xy, w, h, title, lines, edgecolor, title_color, fontsize=12.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="white", edgecolor=edgecolor, linewidth=1.6, zorder=2,
    ))
    ax.text(x + 0.25, y + h - 0.35, title, fontsize=12, fontweight="bold",
            color=title_color, ha="left", va="top", zorder=3)
    line_gap = (h - 0.75) / max(len(lines), 1)
    for i, line in enumerate(lines):
        ax.text(x + 0.45, y + h - 0.85 - i * line_gap, line,
                fontsize=fontsize, color=TEXT_DARK, ha="left", va="top", zorder=3)


def main():
    fig, ax = plt.subplots(figsize=(11, 7.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    ax.set_title(
        "Adversarial debiasing: the math behind the gradient reversal layer",
        fontsize=13, pad=16,
    )

    # ------------------------------------------------------------------
    # Panel 1: the gradient reversal layer itself (forward vs. backward)
    # ------------------------------------------------------------------
    panel(
        ax, (0.4, 5.55), 10.2, 1.85,
        "1.  Gradient Reversal Layer  $R_\\lambda$  (acts on the CLS embedding $z$)",
        [
            r"Forward pass (identity — changes nothing):       $R_\lambda(z) = z$",
            r"Backward pass (reverses & scales the gradient):  $\frac{\partial R_\lambda}{\partial z} = -\lambda I$",
            r"$\Rightarrow$  gradient of $\mathcal{L}_{\mathrm{adv}}$ flips sign and is scaled by $\lambda$ before it reaches the shared encoder",
        ],
        edgecolor=GRL_COLOR, title_color=GRL_COLOR, fontsize=12,
    )

    # ------------------------------------------------------------------
    # Panel 2: the two task losses
    # ------------------------------------------------------------------
    panel(
        ax, (0.4, 3.35), 4.85, 2.0,
        "2a.  Main task  (Depression)",
        [
            r"$\hat{y} = \sigma(w_{\mathrm{main}}^{T} z + b_{\mathrm{main}})$",
            r"$\mathcal{L}_{\mathrm{main}} = \mathrm{BCE}(y,\ \hat{y})$",
            "trained normally:",
            r"$\theta_{\mathrm{enc}}, \theta_{\mathrm{main}}$ minimize $\mathcal{L}_{\mathrm{main}}$",
        ],
        edgecolor=MAIN_COLOR, title_color=MAIN_COLOR, fontsize=11,
    )

    panel(
        ax, (5.75, 3.35), 4.85, 2.0,
        "2b.  Adversary  (Gender)",
        [
            r"$\hat{a} = \mathrm{softmax}(\mathrm{MLP}(R_\lambda(z)))$",
            r"$\mathcal{L}_{\mathrm{adv}} = \mathrm{CE}(a,\ \hat{a})$",
            "tries to predict Gender",
            r"from the CLS embedding $z$",
        ],
        edgecolor=ADV_COLOR, title_color=ADV_COLOR, fontsize=11,
    )

    # ------------------------------------------------------------------
    # Panel 3: combined min-max objective
    # ------------------------------------------------------------------
    panel(
        ax, (0.4, 1.15), 10.2, 2.0,
        "3.  Combined objective  (what the GRL implements in a single backward pass)",
        [
            r"$\min_{\theta_{\mathrm{enc}},\ \theta_{\mathrm{main}}} \ \ \max_{\theta_{\mathrm{adv}}} \ \ \ "
            r"\mathcal{L}_{\mathrm{main}}(\theta_{\mathrm{enc}}, \theta_{\mathrm{main}}) - \lambda\, \mathcal{L}_{\mathrm{adv}}(\theta_{\mathrm{enc}}, \theta_{\mathrm{adv}})$",
            r"$\Rightarrow \ \ \nabla_{\theta_{\mathrm{enc}}} = \nabla_{\theta_{\mathrm{enc}}}\mathcal{L}_{\mathrm{main}} - \lambda\, \nabla_{\theta_{\mathrm{enc}}}\mathcal{L}_{\mathrm{adv}}$",
            r"encoder is pushed to: (i) minimize the main-task loss, (ii) maximize the adversary's loss",
            r"$\Rightarrow$  $z$ becomes predictive of Depression but uninformative about Gender",
        ],
        edgecolor="#555555", title_color="#333333", fontsize=12.5,
    )

    fig.tight_layout()
    out_path = OUT_DIR / "draft_advdebias_math.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved draft figure to {out_path}")
    return out_path


if __name__ == "__main__":
    main()

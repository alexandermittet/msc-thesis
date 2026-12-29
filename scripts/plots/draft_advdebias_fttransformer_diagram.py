"""
DRAFT figure for the MSc defence: how adversarial debiasing attaches to the
FT-Transformer via a gradient reversal layer (GRL).

This is a quick block-diagram sketch meant to be finalized manually
(e.g. redrawn in Figma/PowerPoint). It mirrors the architecture implemented in
scripts/mitigation/inproc/apply_adversarial_debiasing.py:

    Main branch : FTTransformerBinary -> CLS embedding -> Linear head -> logit (Depression) -> BCE loss
    Adversary   : CLS embedding -> GRL(-lambda) -> 2-layer MLP -> logit (Gender) -> CrossEntropy loss

Output: plots/ctrl/methodology/draft_advdebias_fttransformer.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl" / "methodology"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colors (kept in line with the project's muted red/blue palette)
ENCODER_COLOR  = "#dcdcdc"
MAIN_COLOR     = "#4393c3"   # blue  - main task (Depression)
ADV_COLOR      = "#d6604d"   # red   - adversary (Gender)
GRL_COLOR      = "#f4a582"   # light red - GRL highlight
TEXT_DARK      = "#222222"
ARROW_FWD      = "#444444"
ARROW_GRAD     = "#b2182b"


def box(ax, xy, w, h, text, facecolor, fontsize=10, edgecolor="#555555", textcolor=TEXT_DARK, lw=1.4, style="round,pad=0.02,rounding_size=0.06"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=style,
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=textcolor, zorder=3, linespacing=1.25)
    return patch


def arrow(ax, p_from, p_to, color=ARROW_FWD, lw=1.8, style="-|>", connectionstyle="arc3,rad=0.0", ls="-", zorder=2.5):
    a = FancyArrowPatch(
        p_from, p_to,
        arrowstyle=style, mutation_scale=14,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=connectionstyle, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def main():
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Backbone (bottom -> up): inputs -> tokenizer -> CLS+transformer -> CLS embedding
    # ------------------------------------------------------------------
    box(ax, (3.6, 0.3), 3.0, 0.7,
        "Numerical + categorical features\n(Age, CGPA, Financial Stress, Gender, ...)",
        facecolor="#f2f2f2", fontsize=8.5)

    arrow(ax, (5.1, 1.0), (5.1, 1.35))

    box(ax, (3.6, 1.35), 3.0, 0.7,
        "Feature tokenizer\n(linear projection + categorical embeddings)",
        facecolor=ENCODER_COLOR, fontsize=8.5)

    arrow(ax, (5.1, 2.05), (5.1, 2.4))

    box(ax, (3.6, 2.4), 3.0, 0.7,
        "[CLS] token  +  feature tokens",
        facecolor=ENCODER_COLOR, fontsize=9)

    arrow(ax, (5.1, 3.1), (5.1, 3.45))

    box(ax, (3.6, 3.45), 3.0, 0.95,
        "Transformer encoder\n($N$ layers, multi-head self-attention)",
        facecolor=ENCODER_COLOR, fontsize=9.5)

    arrow(ax, (5.1, 4.4), (5.1, 4.75))

    box(ax, (3.85, 4.75), 2.5, 0.65,
        "CLS embedding  $z$  (LayerNorm)",
        facecolor="#fde9d9", edgecolor="#b08252", fontsize=9.5)

    cls_top = (5.1, 5.4)

    # ------------------------------------------------------------------
    # Split into two branches at the CLS embedding
    # ------------------------------------------------------------------
    # Main (task) branch -> goes up-left
    main_x = 2.7
    arrow(ax, cls_top, (main_x, 6.0), color=MAIN_COLOR, lw=2.0,
          connectionstyle="arc3,rad=0.18")
    box(ax, (main_x - 1.15, 6.0), 2.3, 0.65,
        "Linear head\n$\\rightarrow$ logit (Depression)",
        facecolor=MAIN_COLOR, textcolor="white", fontsize=9)
    arrow(ax, (main_x, 6.65), (main_x, 7.05), color=MAIN_COLOR, lw=2.0)
    box(ax, (main_x - 1.2, 7.05), 2.4, 0.4,
        "BCE loss  $\\mathcal{L}_{\\mathrm{main}}$  (Depression label)",
        facecolor="white", edgecolor=MAIN_COLOR, textcolor=MAIN_COLOR, fontsize=8.5)

    # Adversary branch -> goes up-right
    adv_x = 7.7
    arrow(ax, cls_top, (adv_x - 1.05, 5.85), color=ADV_COLOR, lw=2.0,
          connectionstyle="arc3,rad=-0.18")
    box(ax, (adv_x - 1.05, 5.85), 2.1, 0.55,
        "Gradient Reversal Layer\n(GRL, $\\lambda$)",
        facecolor=GRL_COLOR, edgecolor=ADV_COLOR, fontsize=8.5, lw=1.8)
    arrow(ax, (adv_x, 6.4), (adv_x, 6.75), color=ADV_COLOR, lw=2.0)
    box(ax, (adv_x - 1.05, 6.75), 2.1, 0.55,
        "2-layer MLP\n$\\rightarrow$ logit (Gender)",
        facecolor=ADV_COLOR, textcolor="white", fontsize=8.5)
    arrow(ax, (adv_x, 7.3), (adv_x, 7.5), color=ADV_COLOR, lw=0)  # spacer (no visible arrow off-canvas)

    # Adversary loss (placed beside the MLP box, within canvas)
    box(ax, (adv_x + 1.25, 6.75), 2.05, 0.55,
        "Cross-entropy loss\n$\\mathcal{L}_{\\mathrm{adv}}$  (Gender label)",
        facecolor="white", edgecolor=ADV_COLOR, textcolor=ADV_COLOR, fontsize=8)
    arrow(ax, (adv_x + 1.05, 7.02), (adv_x + 1.25, 7.02), color=ADV_COLOR, lw=1.6)

    # ------------------------------------------------------------------
    # Forward-pass legend label near the split point
    # ------------------------------------------------------------------
    ax.text(5.1, 5.25, "$z$", ha="center", va="center", fontsize=11, style="italic", zorder=4)

    # ------------------------------------------------------------------
    # Gradient-reversal annotation: curved dashed arrow showing -lambda * grad
    # flowing from the adversary back through the GRL into the encoder
    # ------------------------------------------------------------------
    grad_arrow = FancyArrowPatch(
        (adv_x - 0.05, 5.85), (5.6, 4.85),
        arrowstyle="-|>", mutation_scale=14,
        color=ARROW_GRAD, linewidth=1.8, linestyle=(0, (5, 3)),
        connectionstyle="arc3,rad=0.35", zorder=4,
    )
    ax.add_patch(grad_arrow)
    ax.text(7.55, 5.35,
            "backward pass:\nGRL negates the adversary's\ngradient ($-\\lambda \\cdot \\nabla$) before it\nreaches the shared encoder",
            ha="left", va="center", fontsize=8, color=ARROW_GRAD, style="italic", linespacing=1.2)

    # ------------------------------------------------------------------
    # Bracket / label calling out the shared encoder vs. the two heads
    # ------------------------------------------------------------------
    ax.text(1.7, 2.85, "shared\nFT-Transformer\nencoder", ha="center", va="center",
            fontsize=9.5, color="#555555", linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#aaaaaa"))
    arrow(ax, (2.45, 2.85), (3.55, 2.85), color="#aaaaaa", lw=1.2, style="-")

    ax.text(9.6, 6.6, "adversary\n(debiasing head)", ha="center", va="center",
            fontsize=9, color=ADV_COLOR, linespacing=1.2)

    # ------------------------------------------------------------------
    # Title
    # ------------------------------------------------------------------
    ax.set_title(
        "Adversarial debiasing attached to the FT-Transformer via a gradient reversal layer",
        fontsize=12, pad=14,
    )

    # Legend
    legend_elems = [
        Line2D([0], [0], color=ARROW_FWD, lw=1.8, label="forward pass (shared backbone)"),
        Line2D([0], [0], color=MAIN_COLOR, lw=2.0, label="main-task branch (Depression)"),
        Line2D([0], [0], color=ADV_COLOR, lw=2.0, label="adversary branch (Gender)"),
        Line2D([0], [0], color=ARROW_GRAD, lw=1.8, ls=(0, (5, 3)), label="reversed gradient ($-\\lambda \\cdot \\nabla$) in backward pass"),
    ]
    ax.legend(handles=legend_elems, loc="lower right", fontsize=8, frameon=True,
              bbox_to_anchor=(1.0, -0.02))

    fig.tight_layout()
    out_path = OUT_DIR / "draft_advdebias_fttransformer.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved draft figure to {out_path}")
    return out_path


if __name__ == "__main__":
    main()

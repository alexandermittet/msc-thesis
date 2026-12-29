"""
Bar chart: DST model comparison — AUROC, AUPRG, avg EUR per model.
Avg EUR is the mean over all 10 subgroups (male, female, male_SES1..4, female_SES1..4).
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

OUT_DIR = Path(__file__).parents[2] / "plots/detection_temp/we ran the models on real world data from dst"
OUT_DIR.mkdir(parents=True, exist_ok=True)

models = ["LR", "XGB", "FT-Transformer"]

auroc  = [0.701, 0.723, 0.718]
auprg  = [0.424, 0.469, 0.460]
# avg EUR = mean of 10 subgroup EUR values (excluding overall N/A)
eur    = [0.8139, 0.8863, 0.86695]

metrics      = ["AUROC", "AUPRG", "EUR"]
metric_vals  = [auroc, auprg, eur]

# Pick 3 colours from the rocket colormap (seaborn)
rocket = sns.color_palette("rocket", as_cmap=True)
colors = [rocket(0.20), rocket(0.52), rocket(0.78)]

x      = np.arange(len(models))
n      = len(metrics)
width  = 0.22
offsets = np.linspace(-(n - 1) / 2 * width, (n - 1) / 2 * width, n)

fig, ax = plt.subplots(figsize=(8, 5))

for i, (metric, vals, color) in enumerate(zip(metrics, metric_vals, colors)):
    bars = ax.bar(x + offsets[i], vals, width, label=metric, color=color)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9,
        )

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 1.08)
ax.set_title("Model Comparison on DST data — AUROC / AUPRG / EUR", fontsize=12)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()

out_path = OUT_DIR / "DST model overview metrics_comparison.pdf"
fig.savefig(out_path, bbox_inches="tight")
print(f"Saved: {out_path}")

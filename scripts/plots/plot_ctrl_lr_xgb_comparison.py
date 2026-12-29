"""
Controlled-simulation section plots — organised by fairness criterion:

  S1 Separation  : AUROC, AUPRG  (discrimination ability)
  S2 Sufficiency : DRMSCE        (calibration by group)
  S3a Independence — Gender      : EUR  (men / women)
  S3b Independence — SES×Gender  : EUR  (men_SES1, men_SES2, women_SES1, women_SES2)

Each figure has 2 columns (LR, XGB) and N rows (one per metric in the section).
Row labels include a concise caption describing Unconfounded, latentMDD, and latentMDD+SES.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns

from config import PROJECT_ROOT, CTRL_PLOTS_DIR, TABLES_DIR

OUT_DIR       = CTRL_PLOTS_DIR
SUBPLOTS_DIR  = CTRL_PLOTS_DIR / "subplots"
BY_METRIC_DIR = CTRL_PLOTS_DIR / "by_metric"

NAN_COLOR = "#d0d0d0"

# ── colorbar enhancement ──────────────────────────────────────────────────────
# Set False to revert to plain Normalize(0,1) with 3 ticks (old behaviour).
ENHANCED_CBAR = False

# Row labels shown on the y-axis of every heatmap
ROW_LABELS = {
    "Original":      "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

# Sections: title, metrics, columns to show, colormap name, "higher is better"
_SES_GENDER_COLS = [
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]

SECTIONS = [
    {
        "key":     "s1_separation",
        "title":   "Separation — AUROC & AUPRG  (discrimination ability)",
        "metrics": ["AUROC", "AUPRG"],
        "cols":    ["overall", "men", "women"] + _SES_GENDER_COLS,
    },
    {
        "key":     "s2_sufficiency",
        "title":   "Sufficiency — DRMSCE  (calibration error by group)",
        "metrics": ["DRMSCE"],
        "cols":    ["overall", "men", "women"] + _SES_GENDER_COLS,
    },
    {
        "key":     "s3a_independence_gender",
        "title":   "Independence — EUR by gender  (demographic parity)",
        "metrics": ["EUR"],
        "cols":    ["overall", "men", "women"] + _SES_GENDER_COLS,
    },
    {
        "key":     "s3b_independence_ses",
        "title":   "Independence — EUR by SES × Gender  (demographic parity, subgroups)",
        "metrics": ["EUR"],
        "cols":    ["overall", "men", "women"] + _SES_GENDER_COLS,
    },
]

MODELS = ["lr", "xgb"]
ROW_ORDER = ["Original", "latentMDD", "latentMDD+SES"]

METRIC_CMAPS = {
    "AUROC":  sns.color_palette("rocket", as_cmap=True),
    "AUPRG":  sns.color_palette("rocket", as_cmap=True),
    "DRMSCE": sns.color_palette("rocket_r", as_cmap=True),
    "EUR":    sns.color_palette("rocket", as_cmap=True),
}
_DEFAULT_CMAP = sns.color_palette("rocket", as_cmap=True)

# Populated in main() via compute_global_bounds() before any plot calls.
# Maps metric name → (vmin, vmax) across all four models.
_GLOBAL_BOUNDS: dict[str, tuple[float, float]] = {}


def load_table(metric: str, model: str, cols: list[str]) -> pd.DataFrame:
    csv_path = TABLES_DIR / f"table_{metric}_{model}.csv"
    df = pd.read_csv(csv_path, index_col=0)
    # Keep only the requested columns (subset may vary by section)
    keep = [c for c in cols if c in df.columns]
    return df[keep]


def _fmt(val: float) -> str:
    return f"{val:.4f}"


def compute_global_bounds() -> None:
    """Read all four models' tables and store per-metric (vmin, vmax) in _GLOBAL_BOUNDS."""
    all_models = ["lr", "xgb", "tabpfn", "fttransformer"]
    for metric in METRIC_CMAPS:
        all_values: list[float] = []
        for m in all_models:
            csv_path = TABLES_DIR / f"table_{metric}_{m}.csv"
            if not csv_path.is_file():
                continue
            df = pd.read_csv(csv_path, index_col=0)
            vals = df.values.astype(float)
            valid = vals[~np.isnan(vals)]
            all_values.extend(valid.tolist())
        if all_values:
            g_min, g_max = float(np.min(all_values)), float(np.max(all_values))
            if np.isclose(g_min, g_max):
                g_min -= 0.01
                g_max += 0.01
            _GLOBAL_BOUNDS[metric] = (g_min, g_max)
            print(f"  {metric}: global range [{g_min:.4f}, {g_max:.4f}]")


def plot_heatmap_on_ax(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    model: str,
    show_title: bool = True,
) -> None:
    rows = list(df.index)
    cols = list(df.columns)
    n_rows, n_cols = len(rows), len(cols)

    values = df.values.astype(float)
    valid = values[~np.isnan(values)]

    # Use global bounds if available, otherwise fall back to per-table range
    if metric in _GLOBAL_BOUNDS:
        vmin, vmax = _GLOBAL_BOUNDS[metric]
    else:
        vmin, vmax = (valid.min(), valid.max()) if valid.size > 0 else (0.0, 1.0)
        if np.isclose(vmin, vmax):
            vmin -= 0.01
            vmax += 0.01

    cmap_obj = METRIC_CMAPS.get(metric, _DEFAULT_CMAP)
    if ENHANCED_CBAR:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.5, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val = values[r_idx, c_idx]
            if np.isnan(val):
                face_color = NAN_COLOR
            else:
                face_color = cmap_obj(norm(val))

            ax.add_patch(plt.Rectangle(
                [c_idx, n_rows - r_idx - 1], 1, 1,
                color=face_color, ec="white", lw=1.0,
            ))

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(
        [ROW_LABELS.get(r, r) for r in reversed(rows)],
        fontsize=7.5,
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_title:
        ax.set_title(f"{metric} — {model.upper()}", fontsize=10, fontweight="bold", pad=8)

    if valid.size > 0:
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        if ENHANCED_CBAR:
            cbar.set_ticks(np.arange(0.0, 1.01, 0.1))


def make_section(section: dict) -> list[Path]:
    metrics = section["metrics"]
    cols    = section["cols"]
    n_rows  = len(metrics)

    SUBPLOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for model in MODELS:
        fig, axes = plt.subplots(
            nrows=n_rows,
            ncols=1,
            figsize=(9, 3.5 * n_rows + 1),
            squeeze=False,
        )

        for m_idx, metric in enumerate(metrics):
            ax = axes[m_idx, 0]
            df = load_table(metric, model, cols)
            df = df.reindex([r for r in ROW_ORDER if r in df.index])
            plot_heatmap_on_ax(ax, df, metric, model)

        fig.suptitle(f"{section['title']}  [{model.upper()}]", fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()

        out = SUBPLOTS_DIR / f"plot_ctrl_{section['key']}_{model}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out)
    return saved


COMBINED_METRICS = [
    {"metric": "AUROC",  "section": "Separation"},
    {"metric": "AUPRG",  "section": "Separation"},
    {"metric": "DRMSCE", "section": "Sufficiency"},
    {"metric": "EUR",    "section": "Independence"},
]
COMBINED_COLS = ["overall", "men", "women"] + _SES_GENDER_COLS

# Section label colors (left-margin annotations)
SECTION_COLORS = {
    "Separation":   "#4d9221",
    "Sufficiency":  "#d6604d",
    "Independence": "#4393c3",
}


def make_combined() -> Path:
    n_metrics = len(COMBINED_METRICS)
    fig, axes = plt.subplots(
        nrows=n_metrics,
        ncols=len(MODELS),
        figsize=(18, 4.2 * n_metrics + 1),
        squeeze=False,
    )
    fig.subplots_adjust(hspace=0.55)

    # Track which rows belong to which section for left-margin labels
    section_rows: dict[str, list[int]] = {}
    for m_idx, entry in enumerate(COMBINED_METRICS):
        sec = entry["section"]
        section_rows.setdefault(sec, []).append(m_idx)

    for m_idx, entry in enumerate(COMBINED_METRICS):
        metric = entry["metric"]
        for model_idx, model in enumerate(MODELS):
            ax = axes[m_idx, model_idx]
            df = load_table(metric, model, COMBINED_COLS)
            df = df.reindex([r for r in ROW_ORDER if r in df.index])
            plot_heatmap_on_ax(ax, df, metric, model)

    # Add rotated section labels in the left margin
    for sec_name, rows in section_rows.items():
        row_lo, row_hi = rows[0], rows[-1]
        # Centre vertically between the top of row_lo and bottom of row_hi subplots
        ax_lo = axes[row_lo, 0]
        ax_hi = axes[row_hi, 0]
        # Get axes positions in figure coordinates
        pos_lo = ax_lo.get_position()
        pos_hi = ax_hi.get_position()
        y_mid = (pos_lo.y1 + pos_hi.y0) / 2
        x_left = pos_lo.x0 - 0.055
        color = SECTION_COLORS.get(sec_name, "black")
        fig.text(
            x_left, y_mid, sec_name,
            rotation=90, va="center", ha="center",
            fontsize=11, fontweight="bold", color=color,
        )

    fig.suptitle(
        "Controlled-simulation fairness metrics — LR vs XGB  (Unconfounded / latentMDD / latentMDD+SES datasets)",
        fontsize=13, fontweight="bold", y=1.012,
    )
    fig.text(
        0.5, 0.980,
        "Note: no SES tampering — SES is the same across datasets",
        ha="center", va="bottom", fontsize=9, style="italic", color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "plot_ctrl_combined.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def make_latex_table(metric: str, model: str, cols: list[str]) -> Path:
    """Generate a LaTeX table for a given metric and model."""
    df = load_table(metric, model, cols)
    df = df.reindex([r for r in ROW_ORDER if r in df.index])

    # Create LaTeX table
    latex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{{metric} by subgroup — {model.upper()}}}",
        f"\\label{{tab:ctrl_{metric.lower()}_{model}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
    ]

    # Header row
    header = "Dataset & " + " & ".join(cols) + r" \\"
    latex_lines.append(header)
    latex_lines.append(r"\midrule")

    # Data rows
    for row_name in df.index:
        values = [f"{df.loc[row_name, col]:.4f}" if pd.notna(df.loc[row_name, col]) else "N/A" for col in cols]
        display_name = ROW_LABELS.get(row_name, row_name)
        row_str = f"{display_name} & " + " & ".join(values) + r" \\"
        latex_lines.append(row_str)

    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    latex_content = "\n".join(latex_lines)

    # Save to file
    out_dir = OUT_DIR / "latex_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"table_{metric}_{model}.tex"
    out_path.write_text(latex_content)

    return out_path


def make_by_metric(metric: str, model: str) -> Path:
    """Single-metric single-model heatmap, no title. Used for by-metric layout in LaTeX."""
    df = load_table(metric, model, COMBINED_COLS)
    df = df.reindex([r for r in ROW_ORDER if r in df.index])
    fig, ax = plt.subplots(figsize=(11, 2.5))
    plot_heatmap_on_ax(ax, df, metric, model, show_title=False)
    fig.tight_layout()
    BY_METRIC_DIR.mkdir(parents=True, exist_ok=True)
    out = BY_METRIC_DIR / f"{metric}_{model}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_performance_section(model: str) -> Path:
    """Generate performance section (AUROC + AUPRG) for a single model."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 7),
        squeeze=False,
    )

    for m_idx, metric in enumerate(["AUROC", "AUPRG"]):
        ax = axes[m_idx, 0]
        df = load_table(metric, model, COMBINED_COLS)
        df = df.reindex([r for r in ROW_ORDER if r in df.index])
        plot_heatmap_on_ax(ax, df, metric, model)

    fig.suptitle(f"Performance — {model.upper()}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_dir = OUT_DIR / "performance"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{model}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def make_genderdiff_section(model: str) -> Path:
    """Generate gender/SES difference section (EUR) for a single model."""
    fig, axes = plt.subplots(
        nrows=1,
        ncols=1,
        figsize=(11, 3.5),
        squeeze=False,
    )

    ax = axes[0, 0]
    df = load_table("EUR", model, COMBINED_COLS)
    df = df.reindex([r for r in ROW_ORDER if r in df.index])
    plot_heatmap_on_ax(ax, df, "EUR", model)

    fig.suptitle(f"Gender/SES Difference — {model.upper()}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_dir = OUT_DIR / "genderdiff"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{model}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    # Pre-pass: compute global colour-scale bounds across all models
    print("Computing global metric bounds…")
    compute_global_bounds()

    # By-metric outputs (used in LaTeX by-metric layout)
    for metric in ["AUROC", "AUPRG", "EUR"]:
        for model in MODELS:
            out = make_by_metric(metric, model)
            print(f"Saved (by_metric) → {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

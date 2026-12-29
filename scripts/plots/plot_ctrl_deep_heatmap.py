"""
Combined fairness-metrics heatmap for deep models (TabPFN, FT-Transformer) on controlled datasets.

Reads metric tables written by train_ctrl_tabpfn.py / train_ctrl_fttransformer.py from
data/ctrl_outputs/tables/table_{METRIC}_{model}.csv and generates a combined heatmap:
  rows    : AUROC / AUPRG / DRMSCE / EUR
  columns : TabPFN | FT-Transformer

Output:
  plots/ctrl/plot_ctrl_deep_combined.png

Usage:
  python scripts/plots/plot_ctrl_deep_heatmap.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns


from config import PROJECT_ROOT, CTRL_PLOTS_DIR, TABLES_DIR, PRED_ROOT

OUT_DIR       = CTRL_PLOTS_DIR
BY_METRIC_DIR = CTRL_PLOTS_DIR / "by_metric"

MODELS = ["tabpfn", "fttransformer"]
MODEL_DISPLAY = {
    "tabpfn":        "TabPFN",
    "fttransformer": "FT-Transformer",
}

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

ROW_ORDER = ["Unconfounded", "latentMDD", "latentMDD+SES"]
ROW_LABELS = {
    "Unconfounded":  "Unconfounded\n(no synthetic features)",
    "latentMDD":     "latentMDD\n(+ latent confounder: gender-linked)",
    "latentMDD+SES": "latentMDD+SES\n(+ latent confounder + 4-level SES quartiles + 15% SES noise)",
}
ROW_LABELS_SHORT = {
    "Unconfounded":  "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

_SES_GENDER_COLS = [
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]
COMBINED_COLS = ["overall", "men", "women"] + _SES_GENDER_COLS

COMBINED_METRICS = [
    {"metric": "AUROC",  "section": "Separation"},
    {"metric": "AUPRG",  "section": "Separation"},
    {"metric": "DRMSCE", "section": "Sufficiency"},
    {"metric": "EUR",    "section": "Independence"},
]

SECTION_COLORS = {
    "Separation":   "#4d9221",
    "Sufficiency":  "#d6604d",
    "Independence": "#4393c3",
}

NAN_COLOR = "#d0d0d0"

# ── colorbar enhancement ──────────────────────────────────────────────────────
# Set False to revert to plain Normalize(0,1) with 3 ticks (old behaviour).
ENHANCED_CBAR = False


def _fmt(val: float) -> str:
    return f"{val:.4f}"


def load_table(metric: str, model: str, tables_dir: Path) -> pd.DataFrame | None:
    csv_path = tables_dir / f"table_{metric}_{model}.csv"
    if not csv_path.is_file():
        print(f"  [SKIP] table not found: {csv_path}")
        return None
    df = pd.read_csv(csv_path, index_col=0)
    df = df.rename(index={"Original": "Unconfounded"})
    keep = [c for c in COMBINED_COLS if c in df.columns]
    return df[keep]


def compute_global_bounds(tables_dir: Path) -> None:
    """Read all four models' tables and store per-metric (vmin, vmax) in _GLOBAL_BOUNDS."""
    all_models = ["lr", "xgb", "tabpfn", "fttransformer"]
    for metric in METRIC_CMAPS:
        all_values: list[float] = []
        for m in all_models:
            csv_path = tables_dir / f"table_{metric}_{m}.csv"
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
    valid  = values[~np.isnan(values)]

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
        [ROW_LABELS_SHORT.get(r, r) for r in reversed(rows)],
        fontsize=7.5,
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_title:
        display_name = MODEL_DISPLAY.get(model, model.upper())
        ax.set_title(f"{metric} — {display_name}", fontsize=10, fontweight="bold", pad=8)

    if valid.size > 0:
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        if ENHANCED_CBAR:
            cbar.set_ticks(np.arange(0.0, 1.01, 0.1))


def make_latex_table(metric: str, model: str, tables_dir: Path, out_dir: Path) -> Path:
    """Generate a LaTeX table for a given metric and model."""
    df = load_table(metric, model, tables_dir)
    if df is None:
        return None

    df = df.reindex([r for r in ROW_ORDER if r in df.index])

    display_name = MODEL_DISPLAY.get(model, model.upper())

    # Create LaTeX table
    latex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{{metric} by subgroup — {display_name}}}",
        f"\\label{{tab:ctrl_{metric.lower()}_{model}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(COMBINED_COLS) + "}",
        r"\toprule",
    ]

    # Header row (escape underscores for LaTeX)
    escaped_cols = [col.replace("_", r"\_") for col in COMBINED_COLS]
    header = "Dataset & " + " & ".join(escaped_cols) + r" \\"
    latex_lines.append(header)
    latex_lines.append(r"\midrule")

    # Data rows
    for row_name in df.index:
        values = [f"{df.loc[row_name, col]:.4f}" if pd.notna(df.loc[row_name, col]) else "N/A" for col in COMBINED_COLS]
        row_str = f"{ROW_LABELS_SHORT.get(row_name, row_name)} & " + " & ".join(values) + r" \\"
        latex_lines.append(row_str)

    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    latex_content = "\n".join(latex_lines)

    # Save to file
    latex_dir = out_dir / "latex_tables"
    latex_dir.mkdir(parents=True, exist_ok=True)
    out_path = latex_dir / f"table_{metric}_{model}.tex"
    out_path.write_text(latex_content)

    return out_path


def _load_params_note_heatmap(pred_root: Path) -> str:
    """Build a two-line hyperparam note for both models."""
    lines = []
    for model_name in MODELS:
        params_path = pred_root / model_name / "params.json"
        if not params_path.is_file():
            continue
        with open(params_path) as f:
            p = json.load(f)
        display = MODEL_DISPLAY.get(model_name, model_name)
        if model_name == "tabpfn":
            lines.append(
                f"{display}: max_train_rows={p.get('max_train_rows')}  "
                f"n_ensemble={p.get('n_ensemble_configurations')}  "
                f"model_version={p.get('model_version')}  seed={p.get('seed')}"
            )
        else:
            lines.append(
                f"{display}: max_train_rows={p.get('max_train_rows')}  "
                f"epochs={p.get('epochs')}  batch_size={p.get('batch_size')}  "
                f"lr={p.get('lr')}  d_token={p.get('d_token')}  "
                f"n_layers={p.get('n_layers')}  n_heads={p.get('n_heads')}  "
                f"patience={p.get('patience')}  seed={p.get('seed')}"
            )
    return "\n".join(lines)


def make_deep_combined(tables_dir: Path, out_dir: Path) -> Path:
    n_metrics = len(COMBINED_METRICS)
    fig, axes = plt.subplots(
        nrows=n_metrics,
        ncols=len(MODELS),
        figsize=(18, 4.2 * n_metrics + 1),
        squeeze=False,
    )
    fig.subplots_adjust(hspace=0.55)

    section_rows: dict[str, list[int]] = {}
    for m_idx, entry in enumerate(COMBINED_METRICS):
        section_rows.setdefault(entry["section"], []).append(m_idx)

    for m_idx, entry in enumerate(COMBINED_METRICS):
        metric = entry["metric"]
        for model_idx, model in enumerate(MODELS):
            ax = axes[m_idx, model_idx]
            df = load_table(metric, model, tables_dir)
            if df is None:
                ax.set_visible(False)
                continue
            df = df.reindex([r for r in ROW_ORDER if r in df.index])
            plot_heatmap_on_ax(ax, df, metric, model)

    # Rotated section labels in the left margin
    for sec_name, rows in section_rows.items():
        row_lo, row_hi = rows[0], rows[-1]
        ax_lo  = axes[row_lo, 0]
        ax_hi  = axes[row_hi, 0]
        pos_lo = ax_lo.get_position()
        pos_hi = ax_hi.get_position()
        y_mid  = (pos_lo.y1 + pos_hi.y0) / 2
        x_left = pos_lo.x0 - 0.055
        color  = SECTION_COLORS.get(sec_name, "black")
        fig.text(
            x_left, y_mid, sec_name,
            rotation=90, va="center", ha="center",
            fontsize=11, fontweight="bold", color=color,
        )

    fig.suptitle(
        "Controlled-simulation fairness metrics — TabPFN vs FT-Transformer  (Unconfounded / latentMDD / latentMDD+SES datasets)",
        fontsize=13, fontweight="bold", y=1.012,
    )

    note = _load_params_note_heatmap(PRED_ROOT)
    if note:
        fig.text(
            0.5, -0.01, note,
            ha="center", va="top", fontsize=8,
            style="italic", color="#444444",
            transform=fig.transFigure,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "plot_ctrl_deep_combined.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def make_deep_by_metric(metric: str, model: str, tables_dir: Path) -> Path:
    """Single-metric single-model heatmap, no title. Used for by-metric layout in LaTeX."""
    df = load_table(metric, model, tables_dir)
    if df is None:
        return None
    df = df.reindex([r for r in ROW_ORDER if r in df.index])
    fig, ax = plt.subplots(figsize=(11, 2.5))
    plot_heatmap_on_ax(ax, df, metric, model, show_title=False)
    fig.tight_layout()
    BY_METRIC_DIR.mkdir(parents=True, exist_ok=True)
    out = BY_METRIC_DIR / f"{metric}_{model}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_deep_performance_section(model: str, tables_dir: Path, out_dir: Path) -> Path:
    """Generate performance section (AUROC + AUPRG) for a single deep model."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 7),
        squeeze=False,
    )

    for m_idx, metric in enumerate(["AUROC", "AUPRG"]):
        ax = axes[m_idx, 0]
        df = load_table(metric, model, tables_dir)
        if df is None:
            ax.set_visible(False)
            continue
        df = df.reindex([r for r in ROW_ORDER if r in df.index])
        plot_heatmap_on_ax(ax, df, metric, model)

    display_name = MODEL_DISPLAY.get(model, model.upper())
    fig.suptitle(f"Performance — {display_name}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    perf_dir = out_dir / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    out = perf_dir / f"{model}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def make_deep_genderdiff_section(model: str, tables_dir: Path, out_dir: Path) -> Path:
    """Generate EUR by gender and SES subgroup section for a single deep model."""
    fig, axes = plt.subplots(
        nrows=1,
        ncols=1,
        figsize=(11, 3.5),
        squeeze=False,
    )

    ax = axes[0, 0]
    df = load_table("EUR", model, tables_dir)
    if df is None:
        ax.set_visible(False)
    else:
        df = df.reindex([r for r in ROW_ORDER if r in df.index])
        plot_heatmap_on_ax(ax, df, "EUR", model)

    display_name = MODEL_DISPLAY.get(model, model.upper())
    fig.suptitle(f"EUR by gender and SES subgroup — {display_name}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    gd_dir = out_dir / "genderdiff"
    gd_dir.mkdir(parents=True, exist_ok=True)
    out = gd_dir / f"{model}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Generate combined fairness heatmap for deep OAB models.")
    p.add_argument("--tables-dir", type=str, default=str(TABLES_DIR))
    p.add_argument("--out-dir",    type=str, default=str(OUT_DIR))
    args = p.parse_args()

    tables_dir = Path(args.tables_dir)
    out_dir = Path(args.out_dir)

    # Pre-pass: compute global colour-scale bounds across all models
    print("Computing global metric bounds…")
    compute_global_bounds(tables_dir)

    # By-metric outputs (used in LaTeX by-metric layout)
    for metric in ["AUROC", "AUPRG", "EUR"]:
        for model in MODELS:
            out = make_deep_by_metric(metric, model, tables_dir)
            if out is not None:
                print(f"Saved (by_metric) → {out.relative_to(PROJECT_ROOT)}")

    print("\nDone.")


if __name__ == "__main__":
    main()

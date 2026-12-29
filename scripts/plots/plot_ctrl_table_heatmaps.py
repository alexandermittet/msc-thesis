"""
Generate one heatmap per CSV found in data/ctrl_outputs/tables/.

Works regardless of table dimensions or missing values:
  - NaN cells are rendered in a neutral grey with an 'N/A' annotation.
  - The colour scale is computed from the non-NaN values only.
  - Both the aggregated tables/ directory and any per-model subdirectories
    (lr/, xgb/, …) are scanned when --all-models is passed.

Usage
-----
    python scripts/plots/plot_ctrl_table_heatmaps.py            # tables/ only
    python scripts/plots/plot_ctrl_table_heatmaps.py --all-models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Set True to skip regeneration (flip back to False to re-enable).
SKIP = False
if SKIP:
    print("plot_ctrl_table_heatmaps: SKIP=True — skipping. Set SKIP=False to regenerate.")
    sys.exit(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
TABLES_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"
OAB_OUTPUTS_DIR = PROJECT_ROOT / "data" / "ctrl_outputs"
OUT_DIR = PROJECT_ROOT / "plots" / "ctrl" / "subplots"

NAN_COLOR = "#d0d0d0"

# ── colorbar enhancement ──────────────────────────────────────────────────────
# Set False to revert to plain Normalize(vmin, vmax) with default ticks.
ENHANCED_CBAR = False
CMAP = "viridis"
# viridis: dark-purple = low, yellow = high.
# For "higher is better" metrics (AUROC, AUPRG, EUR): viridis (yellow = high = good).
# For "lower is better" metrics (DRMSCE): viridis_r (yellow = low = good).
METRIC_CMAPS = {
    "AUROC":  "viridis",
    "AUPRG":  "viridis",
    "DRMSCE": "viridis_r",
    "EUR":    "viridis",
}
CELL_MIN_W = 1.4   # inches per column
CELL_MIN_H = 0.7   # inches per row
FIG_PAD   = 1.2    # extra inches around grid


def _fmt(val: float) -> str:
    """Format a numeric cell value for annotation."""
    return f"{val:.4f}"


def plot_heatmap(
    csv_path: Path,
    out_dir: Path,
    global_bounds: dict[str, tuple[float, float]] | None = None,
) -> None:
    df = pd.read_csv(csv_path, index_col=0)

    rows = list(df.index)
    cols = list(df.columns)
    n_rows, n_cols = len(rows), len(cols)

    values = df.values.astype(float)          # float so NaN is preserved
    valid  = values[~np.isnan(values)]

    # Skip tables with no valid data (all NaNs)
    if valid.size == 0:
        print(f"  skipped → {csv_path.name} (all NaN values)")
        return

    # ── colour scale ──────────────────────────────────────────────────────────
    stem_upper = csv_path.stem.upper()
    detected_metric = next((m for m in METRIC_CMAPS if m in stem_upper), None)

    if global_bounds is not None and detected_metric in global_bounds:
        vmin, vmax = global_bounds[detected_metric]
    elif valid.size > 0:
        vmin, vmax = valid.min(), valid.max()
        # avoid a flat scale when all values are identical
        if np.isclose(vmin, vmax):
            vmin -= 0.01
            vmax += 0.01
    else:
        vmin, vmax = 0.0, 1.0

    # Infer colormap from metric (detected above for bounds)
    cmap_name = METRIC_CMAPS.get(detected_metric, CMAP)
    cmap_obj  = plt.get_cmap(cmap_name)
    if ENHANCED_CBAR and vmin < 0.5 < vmax:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.5, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # ── figure size ───────────────────────────────────────────────────────────
    fig_w = max(4.0, n_cols * CELL_MIN_W + FIG_PAD)
    fig_h = max(2.5, n_rows * CELL_MIN_H + FIG_PAD)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # ── draw cells ────────────────────────────────────────────────────────────
    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val = values[r_idx, c_idx]
            if np.isnan(val):
                face_color = NAN_COLOR
                text       = "N/A"
                text_color = "#888888"
            else:
                face_color = cmap_obj(norm(val))
                text       = _fmt(val)
                # pick dark/light text for contrast
                luminance  = 0.299 * face_color[0] + 0.587 * face_color[1] + 0.114 * face_color[2]
                text_color = "black" if luminance > 0.45 else "white"

            rect = plt.Rectangle(
                [c_idx, n_rows - r_idx - 1], 1, 1,
                color=face_color, ec="white", lw=1.5,
            )
            ax.add_patch(rect)
            ax.text(
                c_idx + 0.5, n_rows - r_idx - 0.5,
                text,
                ha="center", va="center",
                fontsize=9, color=text_color, fontweight="bold",
            )

    # ── axes cosmetics ────────────────────────────────────────────────────────
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([c + 0.5 for c in range(n_cols)])
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=9)
    ax.set_yticks([r + 0.5 for r in range(n_rows)])
    ax.set_yticklabels(list(reversed(rows)), fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ── colour bar (only if there are real values) ────────────────────────────
    if valid.size > 0:
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        if ENHANCED_CBAR:
            cbar.set_ticks(np.linspace(vmin, vmax, 11))

    metric_name = csv_path.stem          # e.g. "table_AUROC"
    # include parent folder name if not the aggregated tables/ dir
    rel = csv_path.parent.relative_to(OAB_OUTPUTS_DIR)
    title = f"{metric_name}  [{rel}]" if str(rel) != "tables" else metric_name
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    # prefix with parent folder to avoid collisions when --all-models is used
    prefix = "" if str(rel) == "tables" else f"{csv_path.parent.name}_"
    out_path = out_dir / f"{prefix}{csv_path.stem}_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(PROJECT_ROOT)}")


def collect_csv_paths(all_models: bool) -> list[Path]:
    if all_models:
        # Only collect per-model tables from subdirectories (lr/, xgb/, …)
        paths: list[Path] = []
        for sub in sorted(OAB_OUTPUTS_DIR.iterdir()):
            if sub.is_dir() and sub.name != "tables":
                paths.extend(sorted(sub.glob("table_*.csv")))
    else:
        # Collect aggregated tables only
        paths = sorted(TABLES_DIR.glob("table_*.csv"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Heatmaps for OAB metric tables.")
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Also scan per-model subdirectories (lr/, xgb/, …).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for PNG files (default: plots/ctrl/subplots).",
    )
    args = parser.parse_args()

    csv_paths = collect_csv_paths(args.all_models)
    if not csv_paths:
        print("No CSV files found.")
        return

    # ── pre-pass: compute global vmin/vmax per metric across all model CSVs ───
    # This ensures all heatmaps for the same metric share the same colour scale,
    # giving maximum contrast within the observed range rather than per-table.
    global_bounds: dict[str, tuple[float, float]] = {}
    for metric in METRIC_CMAPS:
        all_values: list[float] = []
        for p in csv_paths:
            if metric in p.stem.upper():
                df = pd.read_csv(p, index_col=0)
                vals = df.values.astype(float)
                valid = vals[~np.isnan(vals)]
                all_values.extend(valid.tolist())
        if all_values:
            g_min, g_max = float(np.min(all_values)), float(np.max(all_values))
            if np.isclose(g_min, g_max):
                g_min -= 0.01
                g_max += 0.01
            global_bounds[metric] = (g_min, g_max)
            print(f"  {metric}: global range [{g_min:.4f}, {g_max:.4f}]")

    print(f"Generating heatmaps for {len(csv_paths)} table(s)…")
    for p in csv_paths:
        plot_heatmap(p, args.out_dir, global_bounds=global_bounds)
    print("Done.")


if __name__ == "__main__":
    # muted — outputs to plots/ctrl/subplots/ which is no longer used in the thesis
    # main()
    pass

#!/usr/bin/env bash
# Sync plots/ctrl/ → tex/img/ctrl/ via symlinks (falls back to cp -n if ln fails).
# Safe to re-run: skips links/files that already exist.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

link() {
  local dst="$ROOT/$1"
  local src="$ROOT/$2"
  if [[ -e "$dst" || -L "$dst" ]]; then
    return
  fi
  ln -s "$src" "$dst" 2>/dev/null || cp -n "$src" "$dst"
}

# ── Performance (AUROC + AUPRG heatmaps) ─────────────────────────────────────
link tex/img/ctrl/performance/lr.png                        plots/ctrl/performance/lr.png
link tex/img/ctrl/performance/xgb.png                       plots/ctrl/performance/xgb.png
link tex/img/ctrl/deep-models/performance/tabpfn.png        plots/ctrl/deep-models/performance/tabpfn.png
link tex/img/ctrl/deep-models/performance/fttransformer.png plots/ctrl/deep-models/performance/fttransformer.png

# ── Gender differences (EUR heatmaps) ────────────────────────────────────────
link tex/img/ctrl/genderdiff/lr.png                         plots/ctrl/genderdiff/lr.png
link tex/img/ctrl/genderdiff/xgb.png                        plots/ctrl/genderdiff/xgb.png
link tex/img/ctrl/deep-models/genderdiff/tabpfn.png         plots/ctrl/deep-models/genderdiff/tabpfn.png
link tex/img/ctrl/deep-models/genderdiff/fttransformer.png  plots/ctrl/deep-models/genderdiff/fttransformer.png

# ── Calibration curves (shallow models: 3 datasets each) ─────────────────────
link tex/img/ctrl/calibration/lr_Original.png           plots/ctrl/calibration-curves/calibration_curves_lr_Original.png
link tex/img/ctrl/calibration/lr_latentMDD.png          plots/ctrl/calibration-curves/calibration_curves_lr_latentMDD.png
link tex/img/ctrl/calibration/lr_latentMDD_SES.png      "plots/ctrl/calibration-curves/calibration_curves_lr_latentMDD+SES.png"
link tex/img/ctrl/calibration/xgb_Original.png          plots/ctrl/calibration-curves/calibration_curves_xgb_Original.png
link tex/img/ctrl/calibration/xgb_latentMDD.png         plots/ctrl/calibration-curves/calibration_curves_xgb_latentMDD.png
link tex/img/ctrl/calibration/xgb_latentMDD_SES.png     "plots/ctrl/calibration-curves/calibration_curves_xgb_latentMDD+SES.png"

# ── Calibration curves (deep models: single combined image each) ──────────────
link tex/img/ctrl/deep-models/calibration/tabpfn.png        plots/ctrl/calibration-curves/roc_calibration_tabpfn.png
link tex/img/ctrl/deep-models/calibration/fttransformer.png plots/ctrl/calibration-curves/roc_calibration_fttransformer.png

echo "Done. Symlinks under tex/img/ctrl/:"
find "$ROOT/tex/img/ctrl" -type l | sort

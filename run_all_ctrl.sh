#!/usr/bin/env bash
# run_all_ctrl.sh — full controlled-simulation experiment pipeline
# Tuning knobs:
#   SES_NOISE_FRAC: fraction of rows in latentMDD+SES dataset to flip to a different SES
#
# height_cm defaults: men N(175,7), women N(162,6), beta_dep=5
# (13 cm gender gap; depressed students ~5 cm taller on average → Pearson r ≈ 0.24)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"

SES_NOISE_FRAC=0.15

echo "=== Step 1: Generate controlled datasets ==="
$PYTHON scripts/generate_ctrl_datasets.py \
  --ses-noise-frac "$SES_NOISE_FRAC" \
  --seed 42

echo ""
echo "=== Step 2: Train LR + XGBoost and fill metric tables ==="
$PYTHON scripts/models/train_ctrl_lr_xgb.py --models lr xgb

echo ""
echo "=== Step 3: Render heatmaps ==="
$PYTHON scripts/plots/plot_ctrl_table_heatmaps.py --all-models

echo ""
echo "=== Step 4: Render distribution plots ==="
$PYTHON scripts/plots/plot_ctrl_gaussian_distributions.py

echo ""
echo "Done. Outputs:"
echo "  data/ctrl_datasets/          — Original / latentMDD / latentMDD+SES CSVs + JSON sidecars"
echo "  data/ctrl_outputs/{lr,xgb}/  — per-model metric tables + predictions"
echo "  plots/ctrl/                  — heatmaps + distribution plots"

# MSC Pipeline — DTU Computerome

Self-contained fairness-aware ML pipeline. Place this folder on the cluster and run.

## Contents

| File | Purpose |
|---|---|
| `megascript.py` | Full pipeline: dataset generation → LR/XGB/TabPFN/FT-Transformer → fairness metrics → figures |
| `requirements.txt` | Python dependencies |
| `Student Depression Dataset.csv` | Input dataset |

All outputs are written to `results/` next to the script.

## Setup

```bash
conda create -n msc_run python=3.11 -y
conda activate msc_run
pip install -r requirements.txt
```

## Running

```bash
# 1. Verify the environment first (fast, ~30s)
python megascript.py --smoke-only

# 2. Full run
python megascript.py
```

Decisions (GPU/CPU, config chosen, row counts) are logged to `megascript.log`.

## GPU behaviour

| | CPU | GPU (CUDA) |
|---|---|---|
| TabPFN max training rows | 250 | 10 000 |
| FT-Transformer config | SMALL (40 epochs, d=64) | BIG (60 epochs, d=128) |
| Estimated runtime | ~4 h | ~2 h |

GPU is auto-detected via a real `torch.matmul` op (catches driver mismatches).

## Output structure

```
results/
├── datasets/            — 3 generated CSVs (Baseline, latentMDD, latentMDD+SES)
├── outputs/
│   ├── lr/              — predictions + metric tables
│   ├── xgb/
│   ├── tabpfn/
│   ├── fttransformer/
│   └── tables/          — combined per-metric tables (all 4 models)
└── plots/
    ├── by_metric/        — {AUROC,AUPRG,EUR}_{lr,xgb,tabpfn,fttransformer}.pdf
    ├── performance/      — AUROC+AUPRG heatmap per model
    ├── genderdiff/       — EUR heatmap per model
    └── calibration/      — calibration curves per model
```

## Troubleshooting

- **Smoke test fails on a package**: `pip install -r requirements.txt` again, or check the `megascript.log` for the specific import error.
- **TabPFN slow on CPU**: expected — it loads a large pretrained transformer. The 250-row CPU cap keeps it manageable.
- **OOM on GPU**: reduce `TABPFN_MAX_ROWS` at the top of `megascript.py` (default 10 000).

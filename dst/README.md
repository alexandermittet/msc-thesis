# DST pipeline

Single-file pipeline used for the real-world validation inside the Statistics Denmark (DST) research environment. The registry data never left DST and is not in this repository. Only aggregated results appear in the thesis.

## Files

| File | Purpose |
|---|---|
| `megascript/megascript2.0.txt` | Full pipeline: LR, XGBoost, TabPFN and FT-Transformer, subgroup fairness metrics, figures. Rename to `megascript.py` to run. |
| `requirements.txt` | Python dependencies |

## Input

Put the script, `requirements.txt` and exactly one `.csv` in the same folder. The script stops if it finds zero or several.

- Target: `MDDdx` (0/1).
- Dropped: `PNR`, and `id` if present.
- All other columns are features.
- Subgroup columns, also kept as features: `sex` (Male, Female, other) and `income_rank` (1 to 4).

## Running

```bash
pip install -r requirements.txt
python megascript.py --smoke-only           # check the environment
python megascript.py --test-rows 100        # fast end-to-end test
python megascript.py                        # full run: train, eval, plot
python megascript.py --phases eval plot     # rerun from saved predictions
```

GPU is detected with a real CUDA op. With a GPU the FT-Transformer uses the larger config (d_token 128, 3 layers), otherwise the small one (d_token 64, 2 layers). TabPFN trains on at most 250 rows.

## Output

Written next to the script:

```
megascript.log      device, config and row-count decisions
results/
  predictions/      per-model test predictions
  tables/           AUROC, AUPRG, DRMSCE and EUR per subgroup
  plots/            calibration curves, metric comparison, per-metric heatmaps (PDF)
```

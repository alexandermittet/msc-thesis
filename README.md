# Fairness-Aware Machine Learning for MDD Detection in Underdiagnosed Groups

Code for an MSc thesis (University of Copenhagen, 2026) on detecting and mitigating algorithmic bias in Major Depressive Disorder (MDD) detection on tabular data.

Thesis PDF: [msc_thesis_fairness_aware_ml_mdd_detection.pdf](msc_thesis_fairness_aware_ml_mdd_detection.pdf)

## Research question

When a fairness metric flags a subgroup disparity in MDD detection, is the model biased or is it correctly detecting a real prevalence difference, and does the answer change which mitigation method should be applied?

## Approach

- Controlled simulation: three datasets built from one public base dataset. Unconfounded (no injected bias), latentMDD (a simulated gender-confounded proxy feature), latentMDD+SES (latentMDD plus 15% random corruption of socioeconomic-status labels).
- Models: Logistic Regression, XGBoost, TabPFN, FT-Transformer.
- Metrics: AUROC, AUPRG, calibration (ECE curves, DRMSCE) and Expected Under-Representation (EUR), reported per gender and per Gender x SES cell.
- Mitigation: post-processing (Equalized Odds, Calibrated Equalized Odds, Multicalibration) and in-training (Exponentiated Gradient, Zafar fairness constraints, Adversarial Debiasing).
- Real-world validation of the detection findings on Danish health-registry data at Statistics Denmark (DST).

## Repository layout

```
msc_thesis_fairness_aware_ml_mdd_detection.pdf   final thesis
requirements.txt, requirements-frozen.txt         Python dependencies
run_all_ctrl.sh                                   controlled-simulation pipeline (datasets, LR/XGB, plots)
scripts/
  generate_ctrl_datasets.py                       builds the three controlled datasets
  build_subgroup_metric_tables.py                 per-subgroup metric tables
  models/                                         LR/XGB, TabPFN, FT-Transformer training (+ FT configs)
  mitigation/post/                                post-processing methods, runner and plots
  mitigation/inproc/                              in-training methods, runner and plots
  plots/                                          figure scripts for the thesis
  tools/                                          table helpers
data/
  ctrl_datasets/*.json                            generation metadata for the controlled datasets
  ctrl_outputs*/                                  model run parameters and table notes
dst/
  megascript/megascript2.0.txt                    single-file pipeline run inside DST
  requirements.txt, README.md                     environment and usage for the DST run
```

## Data

- DST registry data: the real-world validation used Danish registry microdata accessed through Statistics Denmark. This data cannot be shared and is not in this repository. No row-level data or data derived from it is included. The DST pipeline (`dst/megascript/megascript2.0.txt`) was run inside the DST environment. The thesis reports only aggregated results.
- Control dataset: the public Student Depression Dataset (Kaggle, https://www.kaggle.com/datasets/hopesb/student-depression-dataset). Download it and save it as `data/Student Depression Dataset.csv`. Generated CSVs and model outputs are not included; rerun the scripts to recreate them.

## How to run

```bash
conda create -n msc_run python=3.11 && conda activate msc_run
pip install -r requirements.txt

# controlled simulation: datasets, LR + XGBoost, heatmaps, distribution plots
./run_all_ctrl.sh

# deep models
python scripts/models/train_ctrl_tabpfn.py
python scripts/models/train_ctrl_fttransformer.py

# mitigation
python scripts/mitigation/post/run_all_post.py
python scripts/mitigation/inproc/run_all_in.py
```

DST pipeline: copy `dst/megascript/megascript2.0.txt` to `megascript.py` next to exactly one input CSV and `dst/requirements.txt`, then run `python megascript.py --smoke-only` followed by `python megascript.py`. See `dst/README.md`.

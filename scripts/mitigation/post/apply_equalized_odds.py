"""
Post-processing fairness mitigation: Hardt, Price & Srebro (2016) equalized-odds
threshold optimization via Fairlearn's ThresholdOptimizer.

Reads saved test-set prediction CSVs from data/ctrl_outputs/{model}/ and writes
mitigated predictions + per-subgroup metrics to
data/ctrl_outputs_mitigated/post_eq_odds/{model}/.

Sensitive feature: Gender (Male / Female).

Approach: 5-fold CV within the test set — ThresholdOptimizer is always fitted
out-of-sample. _pmf_predict() extracts soft P(ŷ=1) probabilities from the
randomized threshold classifier so that all four fairness metrics (AUROC, AUPRG,
DRMSCE, EUR) remain comparable to the unmitigated baselines.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from fairlearn.postprocessing import ThresholdOptimizer

# ── path setup ───────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS / "fairness.old"))

from mitigation.post.config import (   # type: ignore
    PRED_ROOT, MITIGATED_PRED_ROOT, MODELS, DATASETS, SES_COLS,
)
from fairness_metrics_common import (   # type: ignore
    auroc_score_safe, auprg_score_safe, drmsce_score_safe, eur_score_safe,
)


# ── constants ────────────────────────────────────────────────────────────────
METRICS   = ["AUROC", "AUPRG", "DRMSCE", "EUR"]
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]


# ── passthrough estimator ────────────────────────────────────────────────────

class _StoredProbs(BaseEstimator, ClassifierMixin):
    """Feeds pre-computed y_prob to ThresholdOptimizer without refitting."""

    classes_ = np.array([0, 1])

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (np.asarray(X).ravel() >= 0.5).astype(int)

    def predict_proba(self, X):
        p = np.asarray(X).ravel()
        return np.column_stack([1.0 - p, p])


# ── data helpers ─────────────────────────────────────────────────────────────

def load_predictions(model: str, dataset: str) -> pd.DataFrame:
    path = PRED_ROOT / model / f"{dataset}_{model}_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    for old in SES_COLS[1:]:   # normalise stale column name
        if old in df.columns:
            df = df.rename(columns={old: "SES_orig"})
    return df


def compute_subgroup_metrics(y_true, y_prob, df):
    gender  = df["Gender"].values
    ses     = df["SES_orig"].values if "SES_orig" in df.columns else None
    results = {}

    subgroups = {
        "men":   gender == "Male",
        "women": gender == "Female",
    }
    if ses is not None:
        for s in range(1, 5):
            subgroups[f"men_SES{s}"]   = (gender == "Male")   & (ses == s)
            subgroups[f"women_SES{s}"] = (gender == "Female") & (ses == s)
    else:
        for s in range(1, 5):
            subgroups[f"men_SES{s}"]   = np.zeros(len(y_true), dtype=bool)
            subgroups[f"women_SES{s}"] = np.zeros(len(y_true), dtype=bool)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for col, mask in subgroups.items():
            mask = np.asarray(mask, dtype=bool)
            if np.sum(mask) == 0:
                results[col] = {m: np.nan for m in METRICS}
                continue
            yt, yp = y_true[mask], y_prob[mask]
            results[col] = {
                "AUROC":  auroc_score_safe(yt, yp),
                "AUPRG":  auprg_score_safe(yt, yp),
                "DRMSCE": drmsce_score_safe(yt, yp, num_bins="sweep"),
                "EUR":    eur_score_safe(y_true, y_prob, group_mask=mask),
            }
    return results


def save_metrics(sg_metrics, out_dir, prefix):
    for metric in METRICS:
        rows = []
        for col in COL_ORDER:
            rows.append({"subgroup": col, metric: sg_metrics.get(col, {}).get(metric, np.nan)})
        pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_metrics_{metric}.csv", index=False)


# ── core algorithm ───────────────────────────────────────────────────────────

def apply_eq_odds_cv(df: pd.DataFrame, n_splits: int = 3, seed: int = 0) -> np.ndarray:
    """n_splits-fold CV: fit ThresholdOptimizer on n-1 folds, extract soft P(ŷ=1) on held-out fold."""
    y_prob_adj = np.empty(len(df), dtype=float)
    y_prob  = df["y_prob"].values
    y_true  = df["y_true"].values
    gender  = df["Gender"].values

    strat = np.array([f"{yt}_{g}" for yt, g in zip(y_true, gender)])
    skf   = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for calib_idx, eval_idx in skf.split(y_prob, strat):
        opt = ThresholdOptimizer(
            estimator=_StoredProbs(),
            constraints="equalized_odds",
            objective="balanced_accuracy_score",
            predict_method="predict_proba",
        )
        opt.fit(
            y_prob[calib_idx].reshape(-1, 1),
            y_true[calib_idx],
            sensitive_features=gender[calib_idx],
        )
        pmf = opt.interpolated_thresholder_._pmf_predict(
            y_prob[eval_idx].reshape(-1, 1),
            sensitive_features=gender[eval_idx],
        )
        y_prob_adj[eval_idx] = pmf[:, 1]

    return y_prob_adj


# ── entry point ──────────────────────────────────────────────────────────────

def run(
    model: str,
    dataset: str,
    seeds: list[int] | None = None,
    n_splits: int = 3,
) -> None:
    """Run equalized-odds CV for each seed and save the per-seed and seed-averaged outputs.

    Per-seed files: {prefix}_seed{s}_predictions.csv
    Averaged file:  {prefix}_predictions.csv  (used by downstream plot scripts)
    """
    if seeds is None:
        seeds = list(range(4))   # seeds 0–3 by default

    print(f"  [eq_odds] {model} / {dataset}  ({len(seeds)} seeds × {n_splits}-fold CV)")
    df = load_predictions(model, dataset)

    out_dir = MITIGATED_PRED_ROOT / "post_eq_odds" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset}_{model}_eq_odds"

    per_seed_probs: list[np.ndarray] = []
    for s in seeds:
        y_prob_s = apply_eq_odds_cv(df, n_splits=n_splits, seed=s)
        per_seed_probs.append(y_prob_s)

        seed_df = df.copy()
        seed_df["y_prob_orig"] = df["y_prob"]
        seed_df["y_prob"] = y_prob_s
        seed_df.to_csv(out_dir / f"{prefix}_seed{s}_predictions.csv", index=False)

    y_prob_avg = np.mean(per_seed_probs, axis=0)

    out_df = df.copy()
    out_df["y_prob_orig"] = df["y_prob"]
    out_df["y_prob"] = y_prob_avg
    out_df.to_csv(out_dir / f"{prefix}_predictions.csv", index=False)

    sg = compute_subgroup_metrics(df["y_true"].values, y_prob_avg, df)
    save_metrics(sg, out_dir, prefix)
    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Equalized-odds post-processing (Hardt et al. 2016)")
    p.add_argument("--model",   choices=MODELS,   default="lr")
    p.add_argument("--dataset", choices=DATASETS, default="Original")
    p.add_argument("--seeds",   type=int, nargs="+", default=list(range(4)),
                   help="Random seeds for CV (default: 0 1 2 3)")
    p.add_argument("--folds",   type=int, default=3)
    args = p.parse_args()
    run(args.model, args.dataset, seeds=args.seeds, n_splits=args.folds)


if __name__ == "__main__":
    main()

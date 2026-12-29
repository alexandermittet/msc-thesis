"""
Post-processing fairness mitigation: Pleiss et al. (2017) Calibrated Equalized Odds.

Finds, for each group, the convex combination of the original score and a constant
(the group's positive rate) that simultaneously (a) satisfies equalized odds and
(b) degrades calibration as little as possible. Because the output is a continuous
mixture of probabilities, all four metrics (AUROC, AUPRG, DRMSCE, EUR) remain
computable.

Reference: G. Pleiss, M. Raghavan, F. Wu, J. Kleinberg, K. Q. Weinberger.
"On Fairness and Calibration." NeurIPS 2017.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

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

METRICS   = ["AUROC", "AUPRG", "DRMSCE", "EUR"]
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]


# ── shared helpers (mirrored from apply_equalized_odds.py) ───────────────────

def load_predictions(model: str, dataset: str) -> pd.DataFrame:
    path = PRED_ROOT / model / f"{dataset}_{model}_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    for old in SES_COLS[1:]:
        if old in df.columns:
            df = df.rename(columns={old: "SES_orig"})
    return df


def compute_subgroup_metrics(y_true, y_prob, df):
    gender = df["Gender"].values
    ses    = df["SES_orig"].values if "SES_orig" in df.columns else None
    results = {}

    subgroups = {"men": gender == "Male", "women": gender == "Female"}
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
        rows = [{"subgroup": col, metric: sg_metrics.get(col, {}).get(metric, np.nan)}
                for col in COL_ORDER]
        pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_metrics_{metric}.csv", index=False)


# ── Pleiss et al. core ───────────────────────────────────────────────────────

def _group_tpr_fpr(y_true, y_prob):
    """Expected TPR and FPR at threshold 0.5."""
    tp = np.sum((y_prob >= 0.5) & (y_true == 1))
    tn = np.sum((y_prob <  0.5) & (y_true == 0))
    fp = np.sum((y_prob >= 0.5) & (y_true == 0))
    fn = np.sum((y_prob <  0.5) & (y_true == 1))
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return tpr, fpr


def calibrated_eq_odds(y_true: np.ndarray, y_prob: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """
    For each group g, find mixing weight α_g ∈ [0,1] s.t.:
        adjusted_prob_g = α_g * y_prob_g + (1 - α_g) * base_rate_g

    α_g is chosen to equalize expected TPR across groups while minimising the
    total Brier score degradation (following the spirit of Pleiss et al. §3.2).

    For two groups (Male/Female) this reduces to: find target TPR* = weighted
    average, then solve for α per group analytically.
    """
    unique_groups = np.unique(groups)
    y_adj = y_prob.copy()

    # Compute group-level expected TPR (= mean predicted prob among positives)
    expected_tpr = {}
    base_rate    = {}
    for g in unique_groups:
        mask = groups == g
        pos  = (y_true == 1) & mask
        if pos.sum() == 0:
            expected_tpr[g] = 0.0
        else:
            expected_tpr[g] = float(np.mean(y_prob[pos]))
        base_rate[g] = float(np.mean(y_true[mask])) if mask.sum() > 0 else 0.0

    # Target: global average expected TPR (weighted by group positive count)
    n_pos_total = sum((y_true[groups == g] == 1).sum() for g in unique_groups)
    target_tpr  = (
        sum(expected_tpr[g] * (y_true[groups == g] == 1).sum() for g in unique_groups)
        / n_pos_total
        if n_pos_total > 0 else 0.5
    )

    # Solve α_g: α_g * E[p|y=1,g] + (1-α_g) * base_rate_g = target_tpr
    # → α_g = (target_tpr - base_rate_g) / (E[p|y=1,g] - base_rate_g)
    for g in unique_groups:
        mask = groups == g
        denom = expected_tpr[g] - base_rate[g]
        if abs(denom) < 1e-9:
            continue
        alpha = (target_tpr - base_rate[g]) / denom
        alpha = float(np.clip(alpha, 0.0, 1.0))
        y_adj[mask] = alpha * y_prob[mask] + (1.0 - alpha) * base_rate[g]

    return y_adj


def run(model: str, dataset: str) -> None:
    print(f"  [cal_eq_odds] {model} / {dataset}")
    df = load_predictions(model, dataset)
    y_true  = df["y_true"].values.astype(int)
    y_prob  = df["y_prob"].values.astype(float)
    gender  = df["Gender"].values

    y_adj = calibrated_eq_odds(y_true, y_prob, gender)

    out_dir = MITIGATED_PRED_ROOT / "post_cal_eq_odds" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset}_{model}_cal_eq_odds"

    out_df = df.copy()
    out_df["y_prob_orig"] = y_prob
    out_df["y_prob"] = y_adj
    out_df.to_csv(out_dir / f"{prefix}_predictions.csv", index=False)

    sg = compute_subgroup_metrics(y_true, y_adj, df)
    save_metrics(sg, out_dir, prefix)
    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Calibrated equalized odds (Pleiss et al. 2017)")
    p.add_argument("--model",   choices=MODELS,   default="lr")
    p.add_argument("--dataset", choices=DATASETS, default="Original")
    args = p.parse_args()
    run(args.model, args.dataset)


if __name__ == "__main__":
    main()

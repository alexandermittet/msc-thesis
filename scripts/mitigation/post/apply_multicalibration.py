"""
Post-processing fairness mitigation: Hébert-Johnson, Kim, Reingold & Rothblum (2018)
Multicalibration.

Iteratively finds subgroups with calibration violations and patches the predicted
probabilities until every subgroup is calibrated. Subgroups used: Male, Female,
and each of the 8 Gender×SES intersections (Male×SES1…4, Female×SES1…4).

Because the algorithm only adjusts probabilities additively (clipped to [0,1]),
all four fairness metrics remain computable from the adjusted y_prob.

Reference: U. Hébert-Johnson, M. Kim, O. Reingold, G. Rothblum.
"Multicalibration: Calibration for the (Computationally-Identifiable) Masses."
ICML 2018. arXiv:1711.08513
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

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


def _build_subgroup_masks(df: pd.DataFrame) -> list[np.ndarray]:
    gender = df["Gender"].values
    ses    = df["SES_orig"].values if "SES_orig" in df.columns else None
    masks  = [
        gender == "Male",
        gender == "Female",
    ]
    if ses is not None:
        for s in range(1, 5):
            masks.append((gender == "Male")   & (ses == s))
            masks.append((gender == "Female") & (ses == s))
    return [m.astype(bool) for m in masks if m.sum() > 0]


def multicalibrate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    masks: list[np.ndarray],
    alpha: float = 0.01,
    max_iter: int = 100,
) -> np.ndarray:
    """
    Iterative multicalibration post-processing (Algorithm 1 from Hébert-Johnson et al.).

    For each subgroup S, if |E[h(x) - y | x ∈ S]| > alpha:
        h(x) -= E[h(x) - y | x ∈ S]   for all x ∈ S

    Repeats until no subgroup has a calibration error larger than alpha.
    Probabilities are clipped to [0, 1] after each update.
    """
    h = y_prob.copy()
    for iteration in range(max_iter):
        max_err = 0.0
        for mask in masks:
            if mask.sum() == 0:
                continue
            err = float(np.mean(h[mask] - y_true[mask]))
            if abs(err) > alpha:
                h[mask] -= err
                h = np.clip(h, 0.0, 1.0)
                max_err = max(max_err, abs(err))
        if max_err <= alpha:
            break
    return h


def run(model: str, dataset: str, alpha: float = 0.01, max_iter: int = 100) -> None:
    print(f"  [multicalib] {model} / {dataset}")
    df = load_predictions(model, dataset)
    y_true = df["y_true"].values.astype(int)
    y_prob = df["y_prob"].values.astype(float)

    masks  = _build_subgroup_masks(df)
    y_adj  = multicalibrate(y_true, y_prob, masks, alpha=alpha, max_iter=max_iter)

    out_dir = MITIGATED_PRED_ROOT / "post_multicalib" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset}_{model}_multicalib"

    out_df = df.copy()
    out_df["y_prob_orig"] = y_prob
    out_df["y_prob"] = y_adj
    out_df.to_csv(out_dir / f"{prefix}_predictions.csv", index=False)

    sg = compute_subgroup_metrics(y_true, y_adj, df)
    save_metrics(sg, out_dir, prefix)
    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Multicalibration post-processing (Hébert-Johnson et al. 2018)")
    p.add_argument("--model",    choices=MODELS,   default="lr")
    p.add_argument("--dataset",  choices=DATASETS, default="Original")
    p.add_argument("--alpha",    type=float, default=0.01,
                   help="Calibration error tolerance (default 0.01)")
    p.add_argument("--max-iter", type=int,   default=100)
    args = p.parse_args()
    run(args.model, args.dataset, alpha=args.alpha, max_iter=args.max_iter)


if __name__ == "__main__":
    main()

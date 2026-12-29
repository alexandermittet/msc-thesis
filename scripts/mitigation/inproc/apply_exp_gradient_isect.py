"""
In-processing fairness mitigation: ExpGrad with Gender×SES intersectional composite
sensitive feature (LR only, EqualizedOdds constraint).

Answers the examiner question: if the algorithm is given intersectional Gender×SES
information rather than just Gender, does mitigation improve and by how much?

Sensitive feature : Gender×SES composite (e.g. "Male_SES1", "Female_SES3")
Constraint        : EqualizedOdds
Model             : LR only (proof-of-concept; extend to XGB if result is interesting)

Outputs:
  → data/ctrl_outputs_mitigated/in/exp_gradient_isect/lr/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.model_selection import train_test_split

_HERE        = Path(__file__).resolve().parent
_SCRIPTS_DIR = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from mitigation.inproc.config import (  # noqa: E402
    DATA_DIR,
    EXP_EPS,
    EXP_MAX_ITER,
    MITIGATED_PRED_ROOT,
)
from models.train_ctrl_lr_xgb import (  # noqa: E402
    build_pipeline,
    build_preprocessor,
    compute_subgroup_metrics,
)

METHOD_DIR = "exp_gradient_isect"
METRICS    = ["AUROC", "AUPRG", "DRMSCE", "EUR"]
COL_ORDER  = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]

DATASET_CSV = {
    "Unconfounded":  "Student_Depression_Unconfounded_ctrl.csv",
    "latentMDD":     "Student_Depression_latentMDD_ctrl.csv",
    "latentMDD+SES": "Student_Depression_latentMDD_SES_ctrl.csv",
}

NON_FEATURE_COLS     = {"id", "Depression"}
OPTIONAL_INJECT_COLS = {"height_cm", "SES"}


def _load_dataset(dataset_label: str) -> pd.DataFrame:
    csv_path = DATA_DIR / DATASET_CSV[dataset_label]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df["Depression"] = df["Depression"].astype(int)
    return df


def _split(df: pd.DataFrame, seed: int):
    y             = df["Depression"].astype(int)
    gender_series = df["Gender"].copy()
    ses_series    = df["SES"].copy() if "SES" in df.columns else None

    drop_cols = set(NON_FEATURE_COLS)
    for col in OPTIONAL_INJECT_COLS:
        if col not in df.columns or df[col].isna().all():
            drop_cols.add(col)
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    strat_key = gender_series.astype(str) + "_" + y.astype(str)
    if ses_series is not None:
        strat_key = strat_key + "_" + ses_series.fillna(-1).astype(int).astype(str)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            feature_df, y, test_size=0.2, random_state=seed, stratify=strat_key,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            feature_df, y, test_size=0.2, random_state=seed, stratify=y,
        )

    return X_train, X_test, y_train, y_test, gender_series, ses_series


def run(dataset: str, seed: int = 42) -> None:
    model = "lr"
    print(f"  [{METHOD_DIR}] {model} / {dataset}")

    df = _load_dataset(dataset)
    X_train, X_test, y_train, y_test, gender_series, ses_series = _split(df, seed)

    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    def _to_dense(X):
        import scipy.sparse as sp
        result = preprocessor.transform(X)
        return result.toarray() if sp.issparse(result) else np.asarray(result)

    X_train_p = _to_dense(X_train)
    X_test_p  = _to_dense(X_test)

    y_train_arr = y_train.values.astype(int)
    y_test_arr  = y_test.values.astype(int)

    gender_train = gender_series.loc[X_train.index].values
    gender_test  = gender_series.loc[X_test.index].values

    # Build Gender×SES composite sensitive feature for training.
    # Falls back to Gender-only if SES is unavailable (shouldn't happen here).
    if ses_series is not None:
        ses_train = ses_series.loc[X_train.index].fillna(-1).astype(int).values
        ses_test  = ses_series.loc[X_test.index].fillna(-1).astype(int).values
        sf_train  = np.array([f"{g}_SES{s}" for g, s in zip(gender_train, ses_train)])
        sf_test   = np.array([f"{g}_SES{s}" for g, s in zip(gender_test,  ses_test)])
    else:
        sf_train = gender_train
        sf_test  = gender_test

    base_est = build_pipeline(
        model_name=model,
        seed=seed,
        lr_max_iter=2000,
        xgb_n_estimators=300,
        xgb_learning_rate=0.05,
        xgb_max_depth=5,
        xgb_subsample=0.9,
        xgb_colsample_bytree=0.9,
    )

    eg = ExponentiatedGradient(
        estimator=base_est,
        constraints=EqualizedOdds(),
        eps=EXP_EPS,
        max_iter=EXP_MAX_ITER,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg.fit(X_train_p, y_train_arr, sensitive_features=sf_train)

    # Weighted average over ensemble predictors for soft scores.
    y_prob = np.zeros(len(X_test_p))
    for i, pred in enumerate(eg.predictors_):
        w = eg.weights_.iloc[i]
        if w > 0:
            y_prob += w * pred.predict_proba(X_test_p)[:, 1]

    test_idx = X_test.index
    eval_meta = pd.DataFrame({"Gender": gender_test}, index=test_idx)
    if ses_series is not None:
        eval_meta["SES_orig"] = pd.to_numeric(
            ses_series.loc[test_idx], errors="coerce"
        ).values

    out_dir = MITIGATED_PRED_ROOT / "in" / METHOD_DIR / model
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = eval_meta.copy()
    pred_df["y_true"] = y_test_arr
    pred_df["y_prob"] = y_prob
    pred_df.to_csv(out_dir / f"{dataset}_{model}_{METHOD_DIR}_predictions.csv", index=False)

    sg = compute_subgroup_metrics(y_test_arr, y_prob, eval_meta)
    for metric in METRICS:
        rows = {col: sg.get(col, {}).get(metric, np.nan) for col in COL_ORDER}
        pd.DataFrame([rows]).to_csv(out_dir / f"table_{metric}.csv", index=False)

    # Print a quick summary to terminal
    print(f"    → {out_dir}")
    eur = sg.get("men_SES2", {}).get("EUR", float("nan"))
    print(f"    men_SES2  EUR = {eur:.4f}")
    eur = sg.get("women_SES2", {}).get("EUR", float("nan"))
    print(f"    women_SES2 EUR = {eur:.4f}")


def main():
    p = argparse.ArgumentParser(
        description="In-processing: ExpGrad with Gender×SES intersectional sensitive feature (LR)"
    )
    p.add_argument("--dataset", choices=list(DATASET_CSV), default="Unconfounded")
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()
    run(args.dataset, seed=args.seed)


if __name__ == "__main__":
    main()

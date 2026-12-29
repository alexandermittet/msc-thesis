"""
In-processing fairness mitigation: Agarwal et al. (2018) reductions approach
via Fairlearn's ExponentiatedGradient for LR and XGB.

Sensitive feature : Gender (binary)
Constraint        : EqualizedOdds (default) or DemographicParity (--constraint dem_parity)

Key design note: ExponentiatedGradient wraps a raw sklearn estimator, NOT a
Pipeline. Preprocessing must be applied separately before fitting.

Outputs:
  eq_odds    → data/ctrl_outputs_mitigated/in/exp_gradient/{lr,xgb}/
  dem_parity → data/ctrl_outputs_mitigated/in/exp_gradient_dp/{lr,xgb}/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
from sklearn.model_selection import train_test_split

_HERE        = Path(__file__).resolve().parent
_SCRIPTS_DIR = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from mitigation.inproc.config import (  # noqa: E402
    DATA_DIR,
    DATASETS,
    EXP_CONSTRAINT,
    EXP_EPS,
    EXP_MAX_ITER,
    MITIGATED_PRED_ROOT,
)
from models.train_ctrl_lr_xgb import (  # noqa: E402
    build_pipeline,
    build_preprocessor,
    compute_subgroup_metrics,
)

METRICS = ["AUROC", "AUPRG", "DRMSCE", "EUR"]
COL_ORDER = [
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
    y              = df["Depression"].astype(int)
    gender_series  = df["Gender"].copy()
    ses_series     = df["SES"].copy() if "SES" in df.columns else None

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


def run(
    model: str,
    dataset: str,
    seed: int = 42,
    constraint_name: str = "eq_odds",
) -> None:
    method_dir = "exp_gradient" if constraint_name == "eq_odds" else "exp_gradient_dp"
    print(f"  [{method_dir}] {model} / {dataset}")

    df = _load_dataset(dataset)
    X_train, X_test, y_train, y_test, gender_series, ses_series = _split(df, seed)

    # Preprocess features (ExponentiatedGradient takes raw arrays, not Pipelines).
    # Convert to dense: sparse output from OneHotEncoder triggers a TypeError in
    # sklearn 1.8.0 that breaks fairlearn's compatibility shim.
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

    # Raw estimator (no preprocessor wrapper — EG needs direct sklearn estimator)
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

    constraint = DemographicParity() if constraint_name == "dem_parity" else EqualizedOdds()
    eg = ExponentiatedGradient(
        estimator=base_est,
        constraints=constraint,
        eps=EXP_EPS,
        max_iter=EXP_MAX_ITER,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg.fit(X_train_p, y_train_arr, sensitive_features=gender_train)

    # Weighted average of predict_proba over the EG ensemble.
    # _pmf_predict uses the private _hs callables which invoke predict (binary),
    # so AUPRG and other probability-sensitive metrics collapse to near zero.
    # Use predictors_ + weights_ directly to get genuine soft scores.
    y_prob = np.zeros(len(X_test_p))
    for i, pred in enumerate(eg.predictors_):
        w = eg.weights_.iloc[i]
        if w > 0:
            y_prob += w * pred.predict_proba(X_test_p)[:, 1]

    # Evaluation metadata
    test_idx = X_test.index
    eval_meta = pd.DataFrame({"Gender": gender_test}, index=test_idx)
    if ses_series is not None:
        eval_meta["SES_orig"] = pd.to_numeric(
            ses_series.loc[test_idx], errors="coerce"
        ).values

    # Save predictions
    out_dir = MITIGATED_PRED_ROOT / "in" / method_dir / model
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = eval_meta.copy()
    pred_df["y_true"] = y_test_arr
    pred_df["y_prob"] = y_prob
    pred_df.to_csv(out_dir / f"{dataset}_{model}_{method_dir}_predictions.csv", index=False)

    sg = compute_subgroup_metrics(y_test_arr, y_prob, eval_meta)
    for metric in METRICS:
        rows = {col: sg.get(col, {}).get(metric, np.nan) for col in COL_ORDER}
        pd.DataFrame([rows]).to_csv(out_dir / f"table_{metric}.csv", index=False)

    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(
        description="In-processing: ExponentiatedGradient (Agarwal et al. 2018)"
    )
    p.add_argument("--model",      choices=["lr", "xgb"], required=True)
    p.add_argument("--dataset",    choices=list(DATASET_CSV), default="Original")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--constraint", choices=["eq_odds", "dem_parity"], default="eq_odds",
                   help="eq_odds → EqualizedOdds; dem_parity → DemographicParity")
    args = p.parse_args()
    run(args.model, args.dataset, seed=args.seed, constraint_name=args.constraint)


if __name__ == "__main__":
    main()

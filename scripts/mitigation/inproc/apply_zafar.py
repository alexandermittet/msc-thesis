"""
In-processing fairness mitigation: Zafar et al. (2017) covariance constraints for LR.

Enforces |cov(z_centered, X·w + b)| <= ZAFAR_EPS via scipy SLSQP (convex optimisation).
This constrains the covariance between the centered sensitive attribute and the
classifier's decision boundary score, directly bounding statistical dependence.

Sensitive feature : Gender (binary: Female=1, Male=0), centred before use
Scope             : LR only — the covariance constraint targets the linear decision
                    score X·w + b, which has no natural analogue for tree models.

Reference: Zafar et al. (2017), "Fairness Constraints: Mechanisms for Fair Classification"

Outputs: data/ctrl_outputs_mitigated/in/zafar/lr/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import train_test_split

_HERE        = Path(__file__).resolve().parent
_SCRIPTS_DIR = _HERE.parent.parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from mitigation.inproc.config import (  # noqa: E402
    DATA_DIR,
    DATASETS,
    MITIGATED_PRED_ROOT,
    ZAFAR_EPS,
    ZAFAR_MAX_ITER,
)
from models.train_ctrl_lr_xgb import (  # noqa: E402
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
    "Original":      "Student_Depression_Original_ctrl.csv",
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
    print(f"  [zafar] lr / {dataset}")

    df = _load_dataset(dataset)
    X_train, X_test, y_train, y_test, gender_series, ses_series = _split(df, seed)

    # Preprocess to dense arrays
    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    def _to_dense(X):
        import scipy.sparse as sp
        result = preprocessor.transform(X)
        return result.toarray() if sp.issparse(result) else np.asarray(result)

    X_train_p = _to_dense(X_train)
    X_test_p  = _to_dense(X_test)

    y_train_arr = y_train.values.astype(float)
    y_test_arr  = y_test.values.astype(int)

    # Sensitive attribute: Female=1, Male=0, then centred
    gender_train = (gender_series.loc[X_train.index].values == "Female").astype(float)
    z_c = gender_train - gender_train.mean()

    n_features = X_train_p.shape[1]
    x0 = np.zeros(n_features + 1)  # [weights..., bias]

    def bce_loss(params: np.ndarray) -> float:
        w, b = params[:-1], params[-1]
        p = expit(X_train_p @ w + b)
        return float(-np.mean(
            y_train_arr * np.log(p + 1e-10) + (1 - y_train_arr) * np.log(1 - p + 1e-10)
        ))

    def bce_grad(params: np.ndarray) -> np.ndarray:
        w, b = params[:-1], params[-1]
        p = expit(X_train_p @ w + b)
        err = p - y_train_arr
        dw = X_train_p.T @ err / len(y_train_arr)
        db = float(np.mean(err))
        return np.append(dw, db)

    def cov_constraint(params: np.ndarray) -> float:
        w, b = params[:-1], params[-1]
        d = X_train_p @ w + b
        cov = float(np.dot(z_c, d) / len(z_c))
        return ZAFAR_EPS - abs(cov)  # >= 0 means constraint satisfied

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(
            bce_loss,
            x0,
            jac=bce_grad,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": cov_constraint}],
            options={"maxiter": ZAFAR_MAX_ITER, "ftol": 1e-7},
        )

    if not result.success:
        print(f"    [warn] SLSQP did not converge: {result.message}")

    w_opt, b_opt = result.x[:-1], result.x[-1]
    y_prob = expit(X_test_p @ w_opt + b_opt)

    # Evaluation metadata
    test_idx = X_test.index
    eval_meta = pd.DataFrame({"Gender": gender_series.loc[test_idx].values}, index=test_idx)
    if ses_series is not None:
        eval_meta["SES_orig"] = pd.to_numeric(
            ses_series.loc[test_idx], errors="coerce"
        ).values

    # Save predictions
    out_dir = MITIGATED_PRED_ROOT / "in" / "zafar" / "lr"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = eval_meta.copy()
    pred_df["y_true"] = y_test_arr
    pred_df["y_prob"] = y_prob
    pred_df.to_csv(out_dir / f"{dataset}_lr_zafar_predictions.csv", index=False)

    sg = compute_subgroup_metrics(y_test_arr, y_prob, eval_meta)
    for metric in METRICS:
        rows = {col: sg.get(col, {}).get(metric, np.nan) for col in COL_ORDER}
        pd.DataFrame([rows]).to_csv(out_dir / f"table_{metric}.csv", index=False)

    print(f"    → {out_dir}")


def main():
    p = argparse.ArgumentParser(
        description="In-processing: Zafar et al. (2017) covariance constraints (LR)"
    )
    p.add_argument("--model",   choices=["lr"], default="lr")
    p.add_argument("--dataset", choices=list(DATASET_CSV), default="Original")
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()
    run(args.dataset, seed=args.seed)


if __name__ == "__main__":
    main()

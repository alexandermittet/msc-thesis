"""
Train TabPFN on all three controlled datasets (Baseline, Proxy, Proxy+Noise) and populate
the four subgroup performance tables (AUROC, AUPRG, DRMSCE, EUR).

Subgroups evaluated:
  men / women                   : Gender == Male / Female  (all datasets)
  men_SES1 … men_SES4           : Gender==Male   & SES==1..4
  women_SES1 … women_SES4       : Gender==Female & SES==1..4

Usage:
  # Local CPU run:
  python scripts/models/train_ctrl_tabpfn.py --run local
  python scripts/models/train_ctrl_tabpfn.py --run local --smoke-test

  # Cloud GPU via Modal (requires: pip install modal && modal setup):
  python scripts/models/train_ctrl_tabpfn.py --run modal --max-train-rows 3000
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFAULT_DATA_DIR   = PROJECT_ROOT / "data" / "ctrl_datasets"
DEFAULT_OUT_ROOT   = PROJECT_ROOT / "data" / "ctrl_outputs"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"

DATASETS = [
    ("Unconfounded",  "Student_Depression_Unconfounded_ctrl.csv"),
    ("latentMDD",     "Student_Depression_latentMDD_ctrl.csv"),
    ("latentMDD+SES", "Student_Depression_latentMDD_SES_ctrl.csv"),
]

ROW_ORDER = ["Unconfounded", "latentMDD", "latentMDD+SES"]

# Subset to run (set to None to run all):
DATASETS_TO_RUN = None
COL_ORDER = [
    "men", "women",
    "men_SES1", "men_SES2", "men_SES3", "men_SES4",
    "women_SES1", "women_SES2", "women_SES3", "women_SES4",
]
METRICS   = ["AUROC", "AUPRG", "DRMSCE", "EUR"]

NON_FEATURE_COLS = {"id", "Depression"}
OPTIONAL_INJECTED_COLS = {"height_cm", "SES"}

MODEL_NAME = "tabpfn"

_MODAL_REMOTE_DATA_DIR = "/mnt/ctrl_datasets"


# ---------------------------------------------------------------------------
# Optional Modal setup — skipped gracefully if `modal` is not installed
# ---------------------------------------------------------------------------

try:
    import modal as _modal

    _modal_image = (
        _modal.Image.debian_slim(python_version="3.11")
        .pip_install("tabpfn>=2.0", "scikit-learn", "pandas", "numpy")
        .add_local_dir(str(DEFAULT_DATA_DIR), remote_path=_MODAL_REMOTE_DATA_DIR)
    )
    _app = _modal.App("msc-tabpfn")

    @_app.function(
        gpu="T4",
        image=_modal_image,
        timeout=600,
    )
    def _train_remote(args_dict: dict) -> dict:
        args_dict = dict(args_dict)
        args_dict["data_dir"] = _MODAL_REMOTE_DATA_DIR
        args_dict["device"] = "cuda"
        return _train_all_datasets(args_dict)

    _MODAL_AVAILABLE = True

except ImportError:
    _MODAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def auroc_score_safe(y_true, y_prob):
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


def auprg_score_safe(y_true, y_prob):
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan

    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=1)
    prevalence = float(np.mean(y_true == 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        precision_gain = (precision[:-1] - prevalence) / ((1 - prevalence) * precision[:-1])
        recall_gain    = (recall[:-1]    - prevalence) / ((1 - prevalence) * recall[:-1])

    msk = np.isfinite(precision_gain) & np.isfinite(recall_gain) & (recall_gain >= 0) & (recall_gain <= 1)
    if np.sum(msk) < 2:
        return np.nan

    rg = recall_gain[msk]
    pg = precision_gain[msk]
    order = np.argsort(rg)
    rg, pg = rg[order], pg[order]
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y=pg, x=rg))
    return float(np.trapz(y=pg, x=rg))


def _get_equal_mass_bins(probs, num_bins=100):
    quantiles = np.arange(1 / num_bins, 1 + 1e-7, 1 / num_bins)
    bin_arr = np.unique(np.quantile(probs, quantiles))
    if len(bin_arr) == 0:
        return np.array([]), np.array([])
    bin_indices = np.clip(np.searchsorted(bin_arr, probs), 0, len(bin_arr) - 1)
    used, counts = np.unique(bin_indices, return_counts=True)
    return bin_arr[used].astype(float), counts.astype(int)


def _bin_data(data, bins):
    bin_idx = np.searchsorted(bins, data[:, 0])
    sort_idx = np.argsort(bin_idx)
    sorted_bins = bin_idx[sort_idx]
    splits = np.searchsorted(sorted_bins, list(range(1, len(bins))))
    return np.split(data[sort_idx], splits)


def _unbiased_l2_ce(binned_data, abort_if_not_monotonic=False):
    def bin_error(data):
        if len(data) < 2:
            raise ValueError("Too few values in bin.")
        diff = abs(np.mean(data[:, 0]) - np.mean(data[:, 1])) ** 2
        var  = np.mean(data[:, 1]) * (1 - np.mean(data[:, 1])) / (len(data) - 1)
        return diff - var

    if abort_if_not_monotonic:
        last = 0.0
        for bd in binned_data:
            if len(bd) == 0:
                continue
            inc = float(np.mean(bd[:, 1]))
            if inc < last:
                raise ValueError("Non-monotonic bins")
            last = inc

    sizes  = np.array([len(x) for x in binned_data], dtype=float)
    probs_ = sizes / np.sum(sizes)
    errors = np.array([bin_error(x) for x in binned_data], dtype=float)
    return float(max(np.dot(probs_, errors), 0.0) ** 0.5)


def drmsce_score_safe(y_true, y_prob):
    if len(y_true) < 10 or np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return np.nan

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    data = np.column_stack([y_prob, y_true])

    def try_bins(n, monotonic):
        thresholds, _ = _get_equal_mass_bins(y_prob, num_bins=n)
        if len(thresholds) == 0:
            raise ValueError("No thresholds")
        return _unbiased_l2_ce(_bin_data(data, thresholds), abort_if_not_monotonic=monotonic)

    upper = min(min(int(round(len(y_prob) / 10)), len(np.unique(y_prob))), 100)
    if upper < 1:
        return np.nan

    curr, lower = min(10, upper), 1
    err = np.nan

    while not (lower == upper == curr):
        try:
            err = try_bins(curr, monotonic=True)
        except ValueError:
            upper = curr - 1
            curr  = int(round(lower + (upper - lower) / 2))
        else:
            lower = curr
            curr  = min(curr * 2, int(round(lower + (upper - lower) / 2)))
        curr = min(upper, max(lower + 1, curr))
        if upper < lower:
            break

    if curr == 1:
        try:
            err = try_bins(curr, monotonic=False)
        except ValueError:
            return np.nan
    return float(err) if np.isfinite(err) else np.nan


def eur_score_safe(y_true, y_prob, group_mask):
    y_true     = np.asarray(y_true,     dtype=int)
    y_prob     = np.asarray(y_prob,     dtype=float)
    group_mask = np.asarray(group_mask, dtype=bool)

    if len(y_true) == 0 or np.sum(y_true) == 0 or np.sum(group_mask) == 0:
        return np.nan

    target_repr = np.sum(y_true[group_mask]) / np.sum(y_true)
    if not np.isfinite(target_repr) or target_repr <= 0:
        return np.nan

    unique_scores, val_counts = np.unique(y_prob, return_counts=True)
    if len(unique_scores) >= 100:
        thresholds, weights = _get_equal_mass_bins(y_prob, num_bins=100)
        if len(thresholds) == 0:
            return np.nan
        weights = weights.astype(float)
    else:
        thresholds = unique_scores
        weights    = val_counts.astype(float)

    lo = int(round((len(thresholds) - 1) * 0.5))
    hi = int(round((len(thresholds) - 1) * 1.0))
    thresholds = thresholds[lo:hi]
    weights    = weights[lo:hi]
    if len(thresholds) == 0:
        return np.nan

    observed = np.array([
        np.sum((y_prob >= t) & group_mask) / max(np.sum(y_prob >= t), 1)
        for t in thresholds
    ], dtype=float)
    observed[np.sum(y_prob >= thresholds[:, None], axis=1) == 0] = np.nan

    rel = np.minimum(observed / target_repr, 1.0)
    valid = ~np.isnan(rel)
    if not np.any(valid):
        return np.nan
    return float(np.sum(rel[valid] * weights[valid]) / np.sum(weights[valid]))


# ---------------------------------------------------------------------------
# Subgroup metric computation
# ---------------------------------------------------------------------------

def compute_subgroup_metrics(y_true, y_prob, eval_df):
    gender  = eval_df["Gender"].values
    ses_oab = eval_df.get("SES_orig", None)

    subgroups = {
        "men":   gender == "Male",
        "women": gender == "Female",
    }

    if ses_oab is not None:
        ses_oab_arr = np.asarray(ses_oab)
        for ses in range(1, 5):
            subgroups[f"men_SES{ses}"]   = (gender == "Male")   & (ses_oab_arr == ses)
            subgroups[f"women_SES{ses}"] = (gender == "Female") & (ses_oab_arr == ses)
    else:
        for ses in range(1, 5):
            subgroups[f"men_SES{ses}"]   = np.zeros(len(y_true), dtype=bool)
            subgroups[f"women_SES{ses}"] = np.zeros(len(y_true), dtype=bool)

    results = {}
    for col, mask in subgroups.items():
        mask = np.asarray(mask, dtype=bool)
        if np.sum(mask) == 0:
            results[col] = {m: np.nan for m in METRICS}
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[col] = {
                "AUROC":  auroc_score_safe(yt, yp),
                "AUPRG":  auprg_score_safe(yt, yp),
                "DRMSCE": drmsce_score_safe(yt, yp),
                "EUR":    eur_score_safe(y_true, y_prob, mask),
            }
    return results


# ---------------------------------------------------------------------------
# Preprocessor builder
# ---------------------------------------------------------------------------

def build_preprocessor(feature_df):
    cat_cols = feature_df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([
                ("imp",    SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols),
        ]
    )


# ---------------------------------------------------------------------------
# Core training logic — runs locally or on the Modal worker
# ---------------------------------------------------------------------------

def _train_all_datasets(args_dict: dict) -> dict:
    """
    Train TabPFN on all datasets and return results as serializable dicts.
    Returns {"predictions": {label: csv_str}, "tables": {metric: csv_str}, "params": dict}.
    """
    data_dir = Path(args_dict["data_dir"])

    version_map = {"v2": ModelVersion.V2, "v2_5": ModelVersion.V2_5, "v2.5": ModelVersion.V2_5}
    model_version  = version_map[args_dict["model_version"]]
    smoke_test     = args_dict.get("smoke_test", False)
    max_train_rows = args_dict.get("max_train_rows", 250)
    test_size      = args_dict.get("test_size", 0.2)
    seed           = args_dict.get("seed", 42)
    device         = args_dict.get("device", "auto")
    n_estimators   = args_dict.get("n_ensemble_configurations", 4)

    tables = {
        metric: pd.DataFrame({"dataset": ROW_ORDER, **{c: np.nan for c in COL_ORDER}})
        for metric in METRICS
    }
    predictions = {}

    for label, fname in DATASETS:
        if DATASETS_TO_RUN is not None and label not in DATASETS_TO_RUN:
            print(f"[SKIP] {label} not in DATASETS_TO_RUN.")
            continue
        csv_path = data_dir / fname
        if not csv_path.is_file():
            print(f"[SKIP] {csv_path} not found.")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {label}  ({csv_path.name})")
        print(f"{'='*60}")

        df = pd.read_csv(csv_path)
        df = df.copy()
        df["Depression"] = df["Depression"].astype(int)

        if smoke_test:
            df = df.head(15).copy()
            if df["Depression"].nunique() < 2:
                df.loc[df.index[0], "Depression"] = 1 - df.loc[df.index[0], "Depression"]
            print(f"  [smoke-test] using {len(df)} rows")

        y = df["Depression"].astype(int)
        gender_series  = df["Gender"].copy()
        ses_oab_series = df["SES"].copy() if "SES" in df.columns else None

        drop_cols = set(NON_FEATURE_COLS)
        for col in OPTIONAL_INJECTED_COLS:
            if col not in df.columns or df[col].isna().all():
                drop_cols.add(col)
        feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        if smoke_test or len(df) < 30:
            test_sz = min(7 / len(df), 0.5)
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_sz, random_state=seed, stratify=y,
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_sz, random_state=seed,
                )
        else:
            strat_key = gender_series.astype(str) + "_" + y.astype(str)
            if ses_oab_series is not None:
                strat_key = strat_key + "_" + ses_oab_series.fillna(-1).astype(int).astype(str)
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_size, random_state=seed,
                    stratify=strat_key,
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_df, y, test_size=test_size, random_state=seed,
                    stratify=y,
                )

        if not smoke_test and len(X_train) > max_train_rows:
            from sklearn.model_selection import StratifiedShuffleSplit
            idx, _ = next(StratifiedShuffleSplit(
                n_splits=1, train_size=max_train_rows, random_state=seed,
            ).split(X_train, y_train))
            X_train = X_train.iloc[idx].reset_index(drop=True)
            y_train = y_train.iloc[idx].reset_index(drop=True)
            print(f"  Subsampled training set to {len(X_train)} rows.")

        test_idx = X_test.index
        eval_meta = pd.DataFrame({"Gender": gender_series.loc[test_idx].values}, index=test_idx)
        if ses_oab_series is not None:
            eval_meta["SES_orig"] = pd.to_numeric(
                ses_oab_series.loc[test_idx], errors="coerce"
            ).values

        y_true = y_test.to_numpy().astype(int)

        preprocessor = build_preprocessor(X_train)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc  = preprocessor.transform(X_test)

        if X_train_proc.shape[0] > 10000:
            warnings.warn("Training rows exceed 10k; TabPFN may be less stable.")
        if X_train_proc.shape[1] > 500:
            warnings.warn("Feature count exceeds 500; TabPFN may degrade.")

        clf = TabPFNClassifier.create_default_for_version(
            version=model_version,
            device=device,
            n_estimators=n_estimators,
            ignore_pretraining_limits=smoke_test,
            random_state=seed,
        )
        print(f"  Fitting TabPFN on {len(X_train_proc)} rows …")
        try:
            clf.fit(X_train_proc, y_train.to_numpy())
            y_prob = clf.predict_proba(X_test_proc)[:, 1]
        except MemoryError:
            print("OOM (CPU). Try --max-train-rows 1000 or --device cpu.", file=sys.stderr)
            sys.exit(1)
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg or "cuda" in msg or "oom" in msg:
                print("OOM (GPU). Try --max-train-rows 1000 or --device cpu.", file=sys.stderr)
                sys.exit(1)
            raise

        pred_df = eval_meta.copy()
        pred_df["y_true"] = y_true
        pred_df["y_prob"] = y_prob
        predictions[label] = pred_df.to_csv(index=False)

        sg_metrics = compute_subgroup_metrics(y_true, y_prob, eval_meta)

        row_idx = ROW_ORDER.index(label)
        for metric in METRICS:
            tbl = tables[metric]
            for col in COL_ORDER:
                val = sg_metrics.get(col, {}).get(metric, np.nan)
                tbl.loc[row_idx, col] = val

        rows = []
        for col in COL_ORDER:
            row = {"subgroup": col}
            row.update(sg_metrics.get(col, {}))
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

    params = {
        "model": MODEL_NAME,
        "backend": args_dict.get("run", "local"),
        "gpu": "T4" if args_dict.get("run") == "modal" else None,
        "max_train_rows": max_train_rows,
        "n_ensemble_configurations": n_estimators,
        "model_version": args_dict["model_version"],
        "test_size": test_size,
        "seed": seed,
        "smoke_test": smoke_test,
    }

    return {
        "predictions": predictions,
        "tables": {metric: tables[metric].to_csv(index=False) for metric in METRICS},
        "params": params,
    }


# ---------------------------------------------------------------------------
# Output writer — always runs locally
# ---------------------------------------------------------------------------

def _save_outputs(results: dict, out_root: Path, tables_dir: Path) -> None:
    model_out = out_root / MODEL_NAME
    model_out.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    for label, csv_str in results["predictions"].items():
        path = model_out / f"{label}_{MODEL_NAME}_predictions.csv"
        path.write_text(csv_str)
        print(f"  Saved predictions -> {path}")

    for metric, csv_str in results["tables"].items():
        new_rows = pd.read_csv(io.StringIO(csv_str)).set_index("dataset")
        new_rows = new_rows[new_rows.notna().any(axis=1)]  # only rows that were actually run
        for path in [model_out / f"table_{metric}.csv",
                     tables_dir / f"table_{metric}_{MODEL_NAME}.csv"]:
            if path.is_file():
                existing = pd.read_csv(path).set_index("dataset")
                existing.update(new_rows)
                out_df = existing.reset_index()
            else:
                out_df = new_rows.reset_index()
            out_df.to_csv(path, index=False)
            print(f"\nWrote {path}")

    params_path = model_out / "params.json"
    params_path.write_text(json.dumps(results["params"], indent=2))
    print(f"Wrote {params_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Train TabPFN on controlled datasets and fill subgroup metric tables."
    )
    p.add_argument(
        "--run", required=True, choices=["local", "modal"],
        help="Execution backend: 'local' (CPU) or 'modal' (cloud GPU via Modal).",
    )
    p.add_argument("--data-dir",   type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-root",   type=str, default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--tables-dir", type=str, default=str(DEFAULT_TABLES_DIR),
                   help="Shared tables directory; writes table_{METRIC}_tabpfn.csv here.")
    p.add_argument("--test-size",  type=float, default=0.2)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--max-train-rows", type=int, default=250,
                   help="Max rows for TabPFN context set. Ignored in --smoke-test mode.")
    p.add_argument("--n-ensemble-configurations", type=int, default=4)
    p.add_argument("--device",        type=str, default="auto")
    p.add_argument("--model-version", type=str, default="v2", choices=["v2", "v2_5", "v2.5"])
    p.add_argument("--smoke-test",    action="store_true",
                   help="Use only 15 rows per dataset for a fast end-to-end check.")
    args = p.parse_args()

    out_root   = Path(args.out_root)
    tables_dir = Path(args.tables_dir)
    args_dict  = vars(args)

    if args.run == "local":
        results = _train_all_datasets(args_dict)

    elif args.run == "modal":
        if not _MODAL_AVAILABLE:
            print(
                "modal is not installed.\n"
                "Run: pip install modal && modal setup",
                file=sys.stderr,
            )
            sys.exit(1)
        print("Submitting job to Modal (GPU: T4) …")
        with _modal.enable_output(), _app.run():
            results = _train_remote.remote(args_dict)

    _save_outputs(results, out_root, tables_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()

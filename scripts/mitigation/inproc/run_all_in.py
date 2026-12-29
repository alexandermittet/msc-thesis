"""
Driver: run all in-processing mitigation methods across models and datasets.

  exp_gradient          : LR + XGB × 3 datasets = 6 runs  (EqualizedOdds)
  exp_gradient_dp       : LR + XGB × 3 datasets = 6 runs  (DemographicParity)
  zafar                 : LR × 3 datasets = 3 runs
  adversarial_debiasing : FT-Transformer × 3 datasets = 3 runs
  # adversarial_debiasing_lr : MUTED (AdvDebias only supported for FT-Transformer)

Each job runs in its own subprocess to avoid XGBoost memory issues when
multiple EG fitting rounds are run back-to-back in a single process.

Usage:
    uv run python scripts/mitigation/inproc/run_all_in.py
    uv run python scripts/mitigation/inproc/run_all_in.py --methods exp_gradient
    uv run python scripts/mitigation/inproc/run_all_in.py --methods exp_gradient_dp
    uv run python scripts/mitigation/inproc/run_all_in.py --methods zafar
    uv run python scripts/mitigation/inproc/run_all_in.py --methods adversarial_debiasing
    uv run python scripts/mitigation/inproc/run_all_in.py --models fttransformer --datasets Original
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_HERE        = Path(__file__).resolve().parent
_SCRIPTS_DIR = _HERE.parent.parent.parent / "scripts"

sys.path.insert(0, str(_SCRIPTS_DIR))
from mitigation.inproc.config import DATASETS  # noqa: E402

EG_MODELS      = ["lr", "xgb"]
EG_DP_MODELS   = ["lr", "xgb"]
ZAFAR_MODELS   = ["lr"]
ADV_MODELS     = ["fttransformer"]
ADV_LR_MODELS  = ["lr"]

ALL_METHODS = [
    "exp_gradient",
    "exp_gradient_dp",
    "zafar",
    "adversarial_debiasing",
    # "adversarial_debiasing_lr",  # MUTED: AdvDebias only supported for FT-Transformer
]

_SCRIPT = {
    "exp_gradient":             _HERE / "apply_exp_gradient.py",
    "exp_gradient_dp":          _HERE / "apply_exp_gradient.py",
    "zafar":                    _HERE / "apply_zafar.py",
    "adversarial_debiasing":    _HERE / "apply_adversarial_debiasing.py",
    "adversarial_debiasing_lr": _HERE / "apply_adversarial_debiasing_lr.py",
}

_MODEL_LISTS = {
    "exp_gradient":             EG_MODELS,
    "exp_gradient_dp":          EG_DP_MODELS,
    "zafar":                    ZAFAR_MODELS,
    "adversarial_debiasing":    ADV_MODELS,
    "adversarial_debiasing_lr": ADV_LR_MODELS,
}


def _run_subprocess(method: str, model: str, dataset: str, seed: int) -> bool:
    script = _SCRIPT[method]
    cmd = [sys.executable, str(script), "--dataset", dataset, "--seed", str(seed)]
    if method in ("exp_gradient", "exp_gradient_dp", "zafar", "adversarial_debiasing_lr"):
        cmd += ["--model", model]
    if method == "exp_gradient_dp":
        cmd += ["--constraint", "dem_parity"]
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser(description="Run all in-processing fairness mitigation")
    p.add_argument("--methods",  nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    p.add_argument("--models",   nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seed",     type=int, default=42)
    args = p.parse_args()

    jobs: list[tuple[str, str, str]] = []
    for method in args.methods:
        base_models = _MODEL_LISTS.get(method, [])
        models = [m for m in base_models if args.models is None or m in args.models]
        for model in models:
            for dataset in args.datasets:
                jobs.append((method, model, dataset))

    print(f"Running {len(jobs)} job(s)\n")
    done, failed = 0, []

    for method, model, dataset in jobs:
        ok = _run_subprocess(method, model, dataset, args.seed)
        if ok:
            done += 1
        else:
            failed.append((method, model, dataset))

    print(f"\nDone: {done}/{len(jobs)} succeeded.")
    if failed:
        print(f"Failed ({len(failed)}):")
        for m, mo, d in failed:
            print(f"  {m}/{mo}/{d}")


if __name__ == "__main__":
    main()

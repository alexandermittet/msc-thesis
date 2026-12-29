"""
Driver: run all post-processing mitigation methods × all models × all datasets.
4 models × 3 datasets × 3 methods = 36 runs.

Usage:
    uv run python scripts/mitigation/post/run_all_post.py
    uv run python scripts/mitigation/post/run_all_post.py --methods eq_odds multicalib
    uv run python scripts/mitigation/post/run_all_post.py --models lr xgb --datasets Original latentMDD
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent.parent / "scripts"))

from mitigation.post.config import MODELS, DATASETS  # type: ignore
from mitigation.post.apply_equalized_odds import run as run_eq_odds  # type: ignore
from mitigation.post.apply_calibrated_eq_odds import run as run_cal_eq_odds  # type: ignore
from mitigation.post.apply_multicalibration import run as run_multicalib  # type: ignore

METHODS = {
    "eq_odds":      run_eq_odds,
    "cal_eq_odds":  run_cal_eq_odds,
    "multicalib":   run_multicalib,
}


def main():
    p = argparse.ArgumentParser(description="Run all post-processing mitigation methods")
    p.add_argument("--models",   nargs="+", choices=MODELS,          default=MODELS)
    p.add_argument("--datasets", nargs="+", choices=DATASETS,        default=DATASETS)
    p.add_argument("--methods",  nargs="+", choices=list(METHODS),   default=list(METHODS))
    args = p.parse_args()

    total   = len(args.models) * len(args.datasets) * len(args.methods)
    done    = 0
    failed  = []

    print(f"Running {total} jobs ({len(args.methods)} methods × "
          f"{len(args.models)} models × {len(args.datasets)} datasets)\n")

    for method_name in args.methods:
        fn = METHODS[method_name]
        print(f"\n{'='*60}")
        print(f"Method: {method_name}")
        print(f"{'='*60}")
        for model in args.models:
            for dataset in args.datasets:
                try:
                    fn(model, dataset)
                    done += 1
                except FileNotFoundError as e:
                    print(f"  [SKIP] {model}/{dataset}: {e}")
                    failed.append((method_name, model, dataset, str(e)))
                except Exception as e:
                    print(f"  [ERROR] {model}/{dataset}: {e}")
                    traceback.print_exc()
                    failed.append((method_name, model, dataset, str(e)))

    print(f"\n{'='*60}")
    print(f"Done: {done}/{total} succeeded.")
    if failed:
        print(f"Failed ({len(failed)}):")
        for method, model, dataset, err in failed:
            print(f"  {method}/{model}/{dataset}: {err}")


if __name__ == "__main__":
    main()

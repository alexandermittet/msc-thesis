"""
Build the four mandatory subgroup performance tables (AUROC, AUPRG, DRMSCE, EUR).

Each table has:
- rows: datasets Baseline, Proxy, Proxy+Noise
- columns (fixed order): men, women, men_SES1, men_SES2, women_SES1, women_SES2

Subgroup definitions (for filling from predictions):
- men / women: Gender Male / Female (all datasets).
- men_SES1, men_SES2, women_SES1, women_SES2: require SES and Gender (meaningful for Proxy+Noise;
  for Baseline and Proxy leave NaN or omit rows in a paper table).

Default: write empty template CSVs with NaN placeholders to data/ctrl_outputs/tables/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"

ROW_ORDER = ["Original", "latentMDD", "latentMDD+SES"]
COL_ORDER = ["men", "women", "men_SES1", "men_SES2", "women_SES1", "women_SES2"]
METRICS = ["AUROC", "AUPRG", "DRMSCE", "EUR"]


def empty_table() -> pd.DataFrame:
    data = np.full((len(ROW_ORDER), len(COL_ORDER)), np.nan, dtype=float)
    return pd.DataFrame(data, index=ROW_ORDER, columns=COL_ORDER)


def main() -> None:
    p = argparse.ArgumentParser(description="Write controlled-simulation subgroup metric table templates (4 metrics).")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory for CSV tables.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for metric in METRICS:
        path = out_dir / f"table_{metric}.csv"
        empty_table().to_csv(path)
        print(f"Wrote {path}")

    readme = out_dir / "README_tables.txt"
    readme.write_text(
        "Subgroup columns (same order in all four tables): "
        + ", ".join(COL_ORDER)
        + "\nRows: Baseline, Proxy, Proxy+Noise.\n"
        "Compare Baseline -> Proxy for Gaussian-overlap effect; Proxy -> Proxy+Noise for SES noise / intersectional structure.\n"
        "SES1/SES2 columns apply to Proxy+Noise; for Baseline and Proxy they are typically left empty (NaN).\n",
        encoding="utf-8",
    )
    print(f"Wrote {readme}")


if __name__ == "__main__":
    main()

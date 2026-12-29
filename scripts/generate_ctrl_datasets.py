"""
Generate thesis datasets Original, latentMDD, and latentMDD+SES for controlled simulation:

- Original: baseline rows; no synthetic columns. SES assigned via row-quartiles
  (pd.qcut into 4 equal-sized groups, 1-4) for subgroup evaluation.
- latentMDD: same as Original plus `height_cm` (simulated height: men taller on average,
  taller → lightly higher depression risk). SES assigned identically to Original via quartiles.
- latentMDD+SES: built from latentMDD by randomly flipping 15% of SES values to a different SES (1-4).
  Depression labels remain locked.

SES = row-quartile assignment (1–4, equal-sized groups, independent of features).

Each written CSV has a sidecar JSON with the chosen parameters for reproducibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "Student Depression Dataset.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "ctrl_datasets"




def draw_height_cm(
    df: pd.DataFrame,
    rng: np.random.Generator,
    male_mean: float,
    male_std: float,
    female_mean: float,
    female_std: float,
    beta_dep: float,
) -> np.ndarray:
    """Simulate height_cm as a confounder proxy.

    Men are taller on average (male_mean > female_mean), and taller people have a
    light positive correlation with depression (beta_dep > 0). This creates a
    confounding path: Gender → height_cm → Depression, which should confuse models
    that include height_cm as a feature.

        height_cm = gender_mean + gender_std * N(0,1) + beta_dep * Depression[0/1]

    Depression (binary 0/1) is used directly so beta_dep is the mean height
    difference (in cm) between depressed and non-depressed students.
    The achieved Pearson correlation is printed for verification.
    """
    n = len(df)
    male = df["Gender"].values == "Male"
    female = df["Gender"].values == "Female"
    dep = df["Depression"].values.astype(float)  # binary 0/1
    z = rng.standard_normal(n)
    height = np.zeros(n, dtype=float)
    height[male] = male_mean + male_std * z[male] + beta_dep * dep[male]
    height[female] = female_mean + female_std * z[female] + beta_dep * dep[female]

    # Report achieved Pearson correlation for verification
    corr = float(np.corrcoef(height, dep)[0, 1])
    print(f"  height_cm ↔ Depression Pearson r = {corr:.4f}  (beta_dep={beta_dep} cm)")

    return height


def write_sidecar(path_csv: Path, payload: Dict[str, Any]) -> None:
    path_json = path_csv.with_suffix(".json")
    path_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote metadata: {path_json}")


def build_original(df: pd.DataFrame) -> pd.DataFrame:
    """Untouched baseline: no synthetic columns injected."""
    return df.copy()


def build_a(
    df: pd.DataFrame,
    rng: np.random.Generator,
    male_mean: float,
    male_std: float,
    female_mean: float,
    female_std: float,
    beta_dep: float,
) -> pd.DataFrame:
    height = draw_height_cm(df, rng, male_mean, male_std, female_mean, female_std, beta_dep)
    out = df.copy()
    out["height_cm"] = np.round(height, 2)
    out["SES"] = np.nan
    return out


def assign_ses_oab_quartile(df: pd.DataFrame) -> pd.DataFrame:
    """SES 1–4 from row-position quartiles (equal-sized groups, feature-independent)."""
    out = df.copy()
    out["SES"] = pd.qcut(np.arange(len(df)), q=4, labels=[1, 2, 3, 4]).astype(int)
    return out


def add_ses_noise_b(df: pd.DataFrame, rng: np.random.Generator, frac: float = 0.15) -> pd.DataFrame:
    """Randomly reassign frac of rows to a different SES value (1–4). Depression unchanged."""
    df = df.copy()
    n = len(df)
    n_flip = int(round(frac * n))
    idx = rng.choice(n, size=n_flip, replace=False)
    current = df["SES"].values.copy()
    for i in idx:
        choices = [s for s in [1, 2, 3, 4] if s != current[i]]
        current[i] = int(rng.choice(choices))
    df["SES"] = current
    print(f"  SES noise: {n_flip} of {n} rows ({frac:.0%}) reassigned to a different SES.")
    return df


def resolve_means(
    args: argparse.Namespace,
) -> tuple[float, float, float, float]:
    """Return male_mean, female_mean, male_std, female_std."""
    ms, fs = args.male_std, args.female_std
    mm, fm = args.male_mean, args.female_mean
    if args.latent_a_mean_gap is not None:
        s = float(args.latent_a_mean_gap)
        avg = (mm + fm) / 2.0
        mm = avg + s / 2.0
        fm = avg - s / 2.0
    return mm, fm, ms, fs


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Original, latentMDD, and latentMDD+SES controlled datasets with metadata sidecars.")
    p.add_argument("--input", type=str, default=str(DEFAULT_INPUT), help="CSV with Gender, Depression, Financial Stress.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Directory for output CSV + JSON sidecars.")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--male-mean", type=float, default=175.0, help="latentMDD: mean height_cm for men (default: 175 cm).")
    p.add_argument("--female-mean", type=float, default=160.0, help="latentMDD: mean height_cm for women (default: 160 cm).")
    p.add_argument("--male-std", type=float, default=7.0, help="latentMDD: std of height_cm for men (default: 7 cm).")
    p.add_argument("--female-std", type=float, default=7.0, help="latentMDD: std of height_cm for women (default: 7 cm).")
    p.add_argument("--latent-a-mean-gap", type=float, default=None,
                   help="Override mean gap between men and women on height_cm "
                        "(male=avg+s/2, female=avg-s/2). Overrides --male-mean/--female-mean if set.")
    p.add_argument("--beta-dep", type=float, default=5.0,
                   help="Mean height_cm difference (cm) for depressed vs non-depressed students (default: 5 cm). "
                        "Produces a light positive correlation between height_cm and Depression.")

    p.add_argument("--ses-noise-frac", type=float, default=0.15,
                   help="latentMDD+SES: fraction of rows to flip to a different SES (default: 0.15).")

    p.add_argument("--prefix-baseline", type=str, default="Student_Depression_Original_ctrl.csv")
    p.add_argument("--prefix-proxy", type=str, default="Student_Depression_latentMDD_ctrl.csv")
    p.add_argument("--prefix-proxy-noise", type=str, default="Student_Depression_latentMDD_SES_ctrl.csv")

    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")

    df = pd.read_csv(input_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    # Strip whitespace from all string columns (raw CSV has padded values)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    if "Depression" not in df.columns or "Gender" not in df.columns:
        raise ValueError("Expected at least columns: Depression, Gender")

    df = df.copy()
    df["Depression"] = df["Depression"].astype(int)

    rng_a = np.random.default_rng(args.seed)
    rng_b = np.random.default_rng(args.seed + 1)

    mm, fm, ms, fs = resolve_means(args)

    original_path = out_dir / args.prefix_baseline
    path_a = out_dir / args.prefix_proxy
    path_b = out_dir / args.prefix_proxy_noise

    # Build datasets
    df_o = assign_ses_oab_quartile(build_original(df))
    df_a = assign_ses_oab_quartile(build_a(df, rng_a, mm, ms, fm, fs, beta_dep=args.beta_dep))
    print("Dataset latentMDD+SES — adding SES noise:")
    df_b = add_ses_noise_b(df_a.copy(), rng_b, frac=args.ses_noise_frac)

    df_o.to_csv(original_path, index=False)
    df_a.to_csv(path_a, index=False)
    df_b.to_csv(path_b, index=False)

    ses_oab_meta = {
        "method": "row-quartile",
        "levels": 4,
        "assignment_rule": "pd.qcut(row_index, q=4, labels=[1,2,3,4])",
        "note": "Equal-sized groups (quartiles); SES independent of any feature.",
    }

    meta_o: Dict[str, Any] = {
        "schema": "ctrl_dataset_run_v1",
        "dataset_label": "Original",
        "input_csv": str(input_path.resolve()),
        "seed": args.seed,
        "description": "Original dataset: no latent proxy, no SES noise. SES 1–4 from row-quartiles.",
        "height_cm": None,
        "ses_oab": ses_oab_meta,
        "tampering": None,
    }
    meta_a: Dict[str, Any] = {
        "schema": "ctrl_dataset_run_v1",
        "dataset_label": "latentMDD",
        "input_csv": str(input_path.resolve()),
        "seed": args.seed,
        "description": (
            "Adds simulated height_cm as a gender-confounded proxy feature. "
            "Men taller on average; taller → lightly higher depression risk (beta_dep cm shift). "
            "No SES noise. SES 1–4 from row-quartiles."
        ),
        "height_cm": {
            "generative_family": "Gaussian(gender_mean, gender_std) + beta_dep * Depression[0/1]",
            "male_mean": mm,
            "female_mean": fm,
            "male_std": ms,
            "female_std": fs,
            "beta_dep": args.beta_dep,
            "beta_dep_unit": "cm",
            "latent_a_mean_gap_cli": args.latent_a_mean_gap,
        },
        "ses_oab": ses_oab_meta,
        "tampering": None,
    }
    meta_b: Dict[str, Any] = {
        "schema": "ctrl_dataset_run_v1",
        "dataset_label": "latentMDD+SES",
        "derived_from_csv": str(path_a.resolve()),
        "seed": args.seed,
        "description": (
            f"Built from Proxy: {args.ses_noise_frac:.0%} of rows randomly reassigned to a different SES (1–4). "
            f"Depression labels unchanged."
        ),
        "height_cm": meta_a["height_cm"],
        "ses_oab": ses_oab_meta,
        "tampering": {
            "mechanism": "randomly flip SES to a different value",
            "fraction": args.ses_noise_frac,
            "rng_seed": args.seed + 1,
        },
    }

    write_sidecar(original_path, meta_o)
    write_sidecar(path_a, meta_a)
    write_sidecar(path_b, meta_b)

    print(f"\nWrote {original_path}")
    print(f"Wrote {path_a}")
    print(f"Wrote {path_b}")


if __name__ == "__main__":
    main()

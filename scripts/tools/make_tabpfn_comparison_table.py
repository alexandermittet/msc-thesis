"""
Build a 3-column LaTeX comparison table for TabPFN:
  n=3000 | n=250 | Δ (250 minus 3000)

Rows: AUROC, AUPRG, DRMSCE, EUR
Values: mean across all datasets (Original/latentMDD/latentMDD+SES)
        and all subgroup columns in each CSV.

Usage
-----
    python scripts/tools/make_tabpfn_comparison_table.py
Writes: tex/img/ctrl/latex_tables/table_tabpfn_comparison.tex
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

OUT_3000 = PROJECT_ROOT / "data" / "ctrl_outputs" / "tabpfn"
OUT_250  = PROJECT_ROOT / "data" / "ctrl_outputs_250" / "tabpfn"
TEX_OUT  = PROJECT_ROOT / "tex" / "img" / "ctrl" / "latex_tables" / "table_tabpfn_comparison.tex"

METRICS = ["AUROC", "AUPRG", "DRMSCE", "EUR"]

METRIC_LABELS = {
    "AUROC":  "AUROC",
    "AUPRG":  "AUPRG",
    "DRMSCE": "DRMSCE",
    "EUR":    "EUR",
}

HIGHER_IS_BETTER = {"AUROC", "AUPRG"}


def mean_of_table(csv_path: Path) -> float:
    df = pd.read_csv(csv_path, index_col=0)
    return float(df.values.astype(float).mean())


def build_tex(rows: list[tuple[str, float, float, float]]) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{TabPFN performance comparison: $n_{\text{train}}^{\max} = 3{,}000$ vs.\ $250$ rows"
        r" (mean across all datasets and subgroups).}",
        r"\label{tab:tabpfn_comparison}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Metric} & $n{=}3000$ & $n{=}250$ & $\Delta$ \\",
        r"\midrule",
    ]
    for metric_label, val_3000, val_250, delta in rows:
        sign = "+" if delta >= 0 else ""
        lines.append(
            rf"{metric_label} & {val_3000:.4f} & {val_250:.4f} & {sign}{delta:.4f} \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = []
    for metric in METRICS:
        p3000 = OUT_3000 / f"table_{metric}.csv"
        p250  = OUT_250  / f"table_{metric}.csv"

        if not p3000.exists():
            print(f"  MISSING: {p3000}")
            continue
        if not p250.exists():
            print(f"  MISSING: {p250} — run the 250-row Modal job first")
            continue

        v3000 = mean_of_table(p3000)
        v250  = mean_of_table(p250)
        delta = v250 - v3000
        rows.append((METRIC_LABELS[metric], v3000, v250, delta))
        print(f"  {metric}: 3000={v3000:.4f}  250={v250:.4f}  Δ={delta:+.4f}")

    if not rows:
        print("No data available yet.")
        return

    TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEX_OUT.write_text(build_tex(rows))
    print(f"\nWrote {TEX_OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

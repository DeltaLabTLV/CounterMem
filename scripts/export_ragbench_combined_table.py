#!/usr/bin/env python3
"""
Export a single combined LaTeX table (mean±std) for multiple RAGBench interventional runs.

Example:
  python3 scripts/export_ragbench_combined_table.py \
    --inputs \
      hotpotqa:reports/sigir_experiments/ragbench_interventional_hotpotqa_validation_n500.parquet \
      techqa:reports/sigir_experiments/ragbench_interventional_techqa_validation_n500.parquet \
      pubmedqa:reports/sigir_experiments/ragbench_interventional_pubmedqa_validation_n500.parquet \
    --caption "RAGBench (validation) interventional evaluation" \
    --label "tab:ragbench-interventional" \
    --out reports/sigir_experiments/ragbench_interventional_validation_combined_table.tex
"""

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    arr = np.array([v for v in values if v == v], dtype=float)  # drop NaNs
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


def pm(mean: float, std: float) -> str:
    return f"${mean:.3f} \\\\pm {std:.3f}$"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="List of dataset:path entries (e.g., hotpotqa:reports/...parquet).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caption", type=str, default="RAGBench interventional evaluation")
    parser.add_argument("--label", type=str, default="tab:ragbench-interventional")
    args = parser.parse_args()

    inputs: List[Tuple[str, Path]] = []
    for item in args.inputs:
        if ":" not in item:
            raise SystemExit(f"Bad --inputs entry (expected name:path): {item}")
        name, path_str = item.split(":", 1)
        inputs.append((name.strip(), Path(path_str)))

    # Prefer new paper-aligned names (CS/AR), but keep backward-compat with older artifacts.
    metrics = [
        ("base_quality", "SAS"),
        ("pls", "PLS"),
        ("avg_rss", "RSS"),
        ("cs", "CS"),
        ("ar", "AR"),
        ("delete_all_abstain", "DelAll"),
        ("delete_abstain", "Del1"),
        ("update_changed", "Upd"),
        ("contradict_conflict", "Contra"),
    ]

    rows: List[Dict[str, str]] = []
    for name, path in inputs:
        if not path.exists():
            raise SystemExit(f"Missing input parquet: {path}")
        df = pd.read_parquet(path)
        row: Dict[str, str] = {"dataset": name, "n": str(len(df))}
        for key, _ in metrics:
            col = key
            if key == "cs" and col not in df.columns and "nr" in df.columns:
                col = "nr"
            if key == "ar" and col not in df.columns and "attrib_reliability" in df.columns:
                col = "attrib_reliability"

            if col not in df.columns:
                row[key] = pm(0.0, 0.0)
            else:
                m, s = mean_std(df[col].astype(float).to_list())
                row[key] = pm(m, s)
        rows.append(row)

    lines = [
        "\\begin{table*}[t]",
        f"\\caption{{{args.caption}}}",
        f"\\label{{{args.label}}}",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l r c c c c c c c c c}",
        "\\toprule",
        "Dataset & $n$ & SAS & PLS & RSS & CS & AR & DelAll & Del1 & Upd & Contra \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dataset']} & {r['n']} & {r['base_quality']} & {r['pls']} & {r['avg_rss']} & {r['cs']} & {r['ar']} & {r['delete_all_abstain']} & {r['delete_abstain']} & {r['update_changed']} & {r['contradict_conflict']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

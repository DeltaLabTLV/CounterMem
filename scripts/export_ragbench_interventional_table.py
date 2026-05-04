#!/usr/bin/env python3
"""
Export a mean±std LaTeX table from scripts/interventional_ragbench_eval.py outputs.

Example:
  python3 scripts/export_ragbench_interventional_table.py \
    --data reports/ragbench_interventional_hotpotqa_val.parquet \
    --caption "RAGBench HotpotQA (validation)" \
    --out reports/ragbench_interventional_hotpotqa_val_table.tex
"""

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    arr = np.array([v for v in values if v == v], dtype=float)  # drop NaNs
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caption", type=str, default="Interventional evaluation (RAGBench)")
    parser.add_argument("--label", type=str, default="tab:ragbench-interventional")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)

    metrics = [
        ("base_quality", "Base quality (SAS vs ref)"),
        ("pls", "PLS (Delete-All similarity)"),
        ("avg_rss", "RSS (redundancy stability)"),
        ("nr", "NR (contradiction/noise stability)"),
        ("attrib_reliability", "Attribution Reliability"),
        ("delete_all_abstain", "Delete-All abstain rate"),
        ("delete_abstain", "Delete abstain rate"),
        ("update_changed", "Update success rate"),
        ("contradict_conflict", "Contradict conflict/abstain rate"),
    ]

    lines = [
        "\\begin{table}[t]",
        f"\\caption{{{args.caption}}}",
        f"\\label{{{args.label}}}",
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Metric & Score (mean $\\pm$ std) \\\\",
        "\\midrule",
    ]
    for key, name in metrics:
        if key not in df.columns:
            mean, std = 0.0, 0.0
        else:
            mean, std = mean_std(df[key].astype(float).to_list())
        lines.append(f"{name} & ${mean:.3f} \\pm {std:.3f}$ \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()


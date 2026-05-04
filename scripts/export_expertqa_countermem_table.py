#!/usr/bin/env python3
"""
Export a mean±std LaTeX table for ExpertQA CounterMem runs (and a few correlation stats).

Example:
  python3 scripts/export_expertqa_countermem_table.py \
    --data reports/sigir_experiments/expertqa_countermem_n500.parquet \
    --out reports/sigir_experiments/expertqa_countermem_n500_table.tex
"""

import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    arr = np.array([v for v in values if v == v], dtype=float)  # drop NaNs
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


def support_fraction(claim_support) -> float:
    if isinstance(claim_support, str):
        try:
            claim_support = json.loads(claim_support)
        except Exception:
            claim_support = []
    if not claim_support:
        return 0.0
    good = 0
    for s in claim_support:
        if not s:
            continue
        s_low = str(s).lower()
        if s_low.startswith(("complete", "partial")):
            good += 1
    return good / len(claim_support)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caption", type=str, default="ExpertQA (n=500)")
    parser.add_argument("--label", type=str, default="tab:expertqa-countermem")
    parser.add_argument("--support-threshold", type=float, default=0.5)
    args = parser.parse_args()

    df = pd.read_parquet(args.data)

    metrics = [
        ("base_quality", "Base quality (SAS vs ref)"),
        ("pls", "PLS (Delete-All similarity)"),
        ("avg_rss", "RSS (redundancy stability)"),
        ("nr", "NR (noise stability)"),
        ("attrib_reliability", "Attribution Reliability"),
        ("support_ratio", "Human support ratio"),
    ]

    # Recompute "human faithful" to avoid depending on any extra file.
    if "claim_support" in df.columns:
        support_frac = df["claim_support"].apply(support_fraction).to_numpy(dtype=float)
        labels = (support_frac >= float(args.support_threshold)).astype(int)
        scores = df.get("attrib_reliability", pd.Series([0.0] * len(df))).fillna(0.0).to_numpy(dtype=float)
        auc = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan")
        ap = average_precision_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan")
        corr = float(np.corrcoef(scores, support_frac)[0, 1]) if len(scores) > 1 else float("nan")
        false_conf = int(((scores >= 0.8) & (labels == 0)).sum())
    else:
        auc = ap = corr = float("nan")
        false_conf = 0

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
    lines.append("\\midrule")
    if auc == auc:
        lines.append(f"ROC-AUC (attrib\\_reliability vs human-faithful) & ${auc:.3f}$ \\\\")
    if ap == ap:
        lines.append(f"PR-AUC (attrib\\_reliability vs human-faithful) & ${ap:.3f}$ \\\\")
    if corr == corr:
        lines.append(f"Pearson corr (attrib\\_reliability vs support frac) & ${corr:.3f}$ \\\\")
    lines.append(f"False-confident count ($\\geq 0.8$ score, human=0) & ${false_conf}$ \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()


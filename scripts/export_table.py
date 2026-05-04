#!/usr/bin/env python3
"""
Format CounterMem results into a LaTeX table (mean ± std).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_results(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf8") as f:
        return json.load(f)


def mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, variance ** 0.5


def to_latex(rows: List[Dict]) -> str:
    metrics = ["base_quality", "pls", "avg_rss", "nr", "attribution_reliability"]
    labels = {
        "base_quality": "Base answer quality (F1 vs gold)",
        "pls": "Parametric Leakage Score (PLS)",
        "avg_rss": "Redundancy Stability (RSS)",
        "nr": "Noise Robustness (NR)",
        "attribution_reliability": "Attribution Reliability",
    }
    stats = {}
    for m in metrics:
        vals = [row[m] for row in rows if m in row]
        stats[m] = mean_std(vals)

    lines = [
        "\\begin{table}[h]",
        "\\caption{Pilot CounterMem scores on \\texttt{data/synred.jsonl}}",
        "\\label{tab:pilot}",
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Metric & Score (mean $\\pm$ std) \\\\",
        "\\midrule",
    ]
    for m in metrics:
        mean, std = stats[m]
        lines.append(f"{labels[m]} & ${mean:.3f} \\pm {std:.3f}$ \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/countermem_results.json"),
        help="Input JSON report from run_countermem.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/countermem_table.tex"),
        help="Output LaTeX table path",
    )
    args = parser.parse_args()

    rows = load_results(args.report)
    latex = to_latex(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(latex, encoding="utf8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

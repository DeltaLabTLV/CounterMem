#!/usr/bin/env python3
"""
Generate LaTeX table from CounterMem results JSON.
"""
import json
import sys
from pathlib import Path
from typing import List, Dict

def format_interval(values: List[float]) -> tuple[float, float]:
    """Return mean and std."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, variance ** 0.5

def generate_table(results_path: Path, output_path: Path) -> None:
    """Generate LaTeX table from JSON results."""
    with results_path.open() as f:
        results = json.load(f)
    
    metrics = {
        "base_quality": [],
        "pls": [],
        "avg_rss": [],
        "nr": [],
        "attribution_reliability": [],
    }
    
    for r in results:
        metrics["base_quality"].append(r["base_quality"])
        metrics["pls"].append(r["pls"])
        metrics["avg_rss"].append(r["avg_rss"])
        metrics["nr"].append(r["nr"])
        metrics["attribution_reliability"].append(r["attribution_reliability"])
    
    mean_quality, std_quality = format_interval(metrics["base_quality"])
    mean_pls, std_pls = format_interval(metrics["pls"])
    mean_rss, std_rss = format_interval(metrics["avg_rss"])
    mean_nr, std_nr = format_interval(metrics["nr"])
    mean_ar, std_ar = format_interval(metrics["attribution_reliability"])
    
    table = f"""\\begin{{table}}[h]
\\caption{{CounterMem scores on synthetic redundancy benchmark}}
\\label{{tab:pilot}}
\\begin{{tabular}}{{lc}}
\\toprule
Metric & Score (mean $\\pm$ std) \\\\
\\midrule
Base answer quality (F1 vs gold) & ${mean_quality:.3f} \\pm {std_quality:.3f}$ \\\\
Parametric Leakage Score (PLS) & ${mean_pls:.3f} \\pm {std_pls:.3f}$ \\\\
Redundancy Stability (RSS) & ${mean_rss:.3f} \\pm {std_rss:.3f}$ \\\\
Noise Robustness (NR) & ${mean_nr:.3f} \\pm {std_nr:.3f}$ \\\\
Attribution Reliability & ${mean_ar:.3f} \\pm {std_ar:.3f}$ \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}"""
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        f.write(table)
    
    print(f"Generated table: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 generate_countermem_table.py <input.json> <output.tex>")
        sys.exit(1)
    
    generate_table(Path(sys.argv[1]), Path(sys.argv[2]))

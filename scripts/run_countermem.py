#!/usr/bin/env python3
"""
Run the CounterMem evaluation pipeline on the synthetic dataset.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.countermem import (
    HeuristicRAGModel,
    CounterMemEvaluator,
    QAExample,
    load_dataset,
    format_interval,
)


def save_report(path: Path, results) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for r in results:
        serializable.append(
            {
                "example_id": r.example_id,
                "base_answer": r.base_answer,
                "base_quality": r.base_quality,
                "pls": r.pls,
                "rss_by_cluster": r.rss_by_cluster,
                "avg_rss": r.avg_rss,
                "nr": r.nr,
                "attribution_reliability": r.attribution_reliability,
            }
        )
    with path.open("w", encoding="utf8") as f:
        json.dump(serializable, f, indent=2)


def build_model(args: argparse.Namespace, dataset: Optional[list[QAExample]]):
    param_mem = {ex.query: ex.answer for ex in dataset} if dataset else {}
    return HeuristicRAGModel(parametric_memory=param_mem, leakage_bias=args.leakage_bias)


def summarize(results) -> None:
    metrics = {
        "base_quality": [],
        "pls": [],
        "avg_rss": [],
        "nr": [],
        "attribution_reliability": [],
    }
    for r in results:
        metrics["base_quality"].append(r.base_quality)
        metrics["pls"].append(r.pls)
        metrics["avg_rss"].append(r.avg_rss)
        metrics["nr"].append(r.nr)
        metrics["attribution_reliability"].append(r.attribution_reliability)

    print("CounterMem summary (mean ± std):")
    for key, vals in metrics.items():
        mean, std = format_interval(vals)
        print(f"  {key:24s}: {mean:.3f} ± {std:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/synred.jsonl"),
        help="Path to JSONL dataset.",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.6,
        help="Jaccard threshold for redundancy clustering.",
    )
    parser.add_argument(
        "--leakage-bias",
        type=float,
        default=0.3,
        help="Probability-like parameter to trigger parametric leakage in the stub model.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/countermem_results.json"),
        help="Where to write detailed metrics.",
    )
    args = parser.parse_args()

    examples = load_dataset(args.data)
    model = build_model(args, examples)
    evaluator = CounterMemEvaluator(model=model, cluster_threshold=args.cluster_threshold)
    results = evaluator.evaluate(examples)
    summarize(results)
    save_report(args.report, results)
    print(f"Saved detailed report to {args.report}")


if __name__ == "__main__":
    main()

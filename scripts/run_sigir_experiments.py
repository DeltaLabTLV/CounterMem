#!/usr/bin/env python3
"""
Batch runner for SIGIR-style experiments on real datasets.

Runs:
  1) RAGBench interventional eval (Delete/Delete-All/Update/Contradict + CounterMem scores)
  2) ExpertQA CounterMem eval + analysis against human support labels

Defaults are intentionally small to keep runtime bounded. Increase --limit as needed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def run(cmd: List[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=str, default="http://localhost:11434")
    parser.add_argument("--model", type=str, default="qwen3:8b")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-docs", type=int, default=2)
    parser.add_argument("--rss-per-cluster", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--ragbench-configs",
        nargs="+",
        default=["hotpotqa", "techqa", "pubmedqa"],
    )
    parser.add_argument("--ragbench-split", type=str, default="validation")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/sigir_experiments"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: List[Dict] = []

    # --- RAGBench ---
    ragbench_all = Path("data/ragbench/ragbench_all.parquet")
    if not ragbench_all.exists():
        raise SystemExit(f"Missing {ragbench_all}. Run: PYTHONPATH=. python3 scripts/download_ragbench.py")

    for cfg in args.ragbench_configs:
        out_parquet = args.out_dir / f"ragbench_interventional_{cfg}_{args.ragbench_split}_n{args.limit}.parquet"
        out_table = args.out_dir / f"ragbench_interventional_{cfg}_{args.ragbench_split}_n{args.limit}_table.tex"
        out_csv = args.out_dir / f"ragbench_interventional_{cfg}_{args.ragbench_split}_n{args.limit}_summary.csv"

        run(
            [
                sys.executable,
                "scripts/interventional_ragbench_eval.py",
                "--data",
                str(ragbench_all),
                "--config",
                cfg,
                "--split",
                args.ragbench_split,
                "--limit",
                str(args.limit),
                "--max-docs",
                str(args.max_docs),
                "--rss-per-cluster",
                str(args.rss_per_cluster),
                "--timeout",
                str(args.timeout),
                "--max-tokens",
                str(args.max_tokens),
                "--workers",
                str(args.workers),
                "--model",
                args.model,
                "--base-url",
                args.base_url,
                "--out",
                str(out_parquet),
            ]
        )
        run(
            [
                sys.executable,
                "scripts/analyze_ragbench_interventional.py",
                "--data",
                str(out_parquet),
                "--out",
                str(out_csv),
            ]
        )
        run(
            [
                sys.executable,
                "scripts/export_ragbench_interventional_table.py",
                "--data",
                str(out_parquet),
                "--caption",
                f"RAGBench {cfg} ({args.ragbench_split}, n={args.limit})",
                "--out",
                str(out_table),
            ]
        )
        summary.append(
            {
                "dataset": "ragbench",
                "config": cfg,
                "split": args.ragbench_split,
                "n": args.limit,
                "out_parquet": str(out_parquet),
                "out_table": str(out_table),
                "out_summary_csv": str(out_csv),
            }
        )

    # --- ExpertQA ---
    expertqa_flat = Path("data/ExpertQA/expertqa_flat.parquet")
    if expertqa_flat.exists():
        out_parquet = args.out_dir / f"expertqa_countermem_n{args.limit}.parquet"
        out_false = args.out_dir / f"expertqa_false_confident_n{args.limit}.csv"

        run(
            [
                sys.executable,
                "scripts/run_expertqa_countermem_ollama.py",
                "--data",
                str(expertqa_flat),
                "--limit",
                str(args.limit),
                "--max-evidence",
                str(args.max_docs),
                "--workers",
                str(args.workers),
                "--model",
                args.model,
                "--base-url",
                args.base_url,
                "--out",
                str(out_parquet),
            ]
        )
        run(
            [
                sys.executable,
                "scripts/analyze_expertqa_countermem.py",
                "--data",
                str(out_parquet),
                "--support-threshold",
                "0.5",
                "--out",
                str(out_false),
            ]
        )
        summary.append(
            {
                "dataset": "expertqa",
                "n": args.limit,
                "out_parquet": str(out_parquet),
                "out_false_confident_csv": str(out_false),
            }
        )

    (args.out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"Wrote {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Run an end-to-end CounterMem suite on a real retrieval pipeline (LangChain retriever).

This orchestrates multiple configs and writes per-config parquet outputs plus a combined parquet.

Default suite (small, paper-oriented):
  - datasets: hotpotqa/techqa/pubmedqa (RAGBench validation queries)
  - corpus: data/kb/txt_sample
  - retrievers: bm25 and faiss
  - k: dataset default (hotpotqa=4, techqa=5, pubmedqa=5)
  - interventions: full (DeleteAll/Del1/RSS/UPDATE/CONTRA/Canary)

Example:
  python3 scripts/run_end2end_suite.py --limit 20 --out-dir reports/end2end_suite
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd


DATASET_DEFAULT_K = {"hotpotqa": 4, "techqa": 5, "pubmedqa": 5}


def run_one(
    *,
    dataset: str,
    retriever: str,
    k: int,
    limit: int,
    corpus_dir: Path,
    faiss_dir: Path,
    out_path: Path,
    model: str,
    max_tokens: int,
    timeout: int,
    seed: int,
) -> None:
    cmd = [
        "python3",
        "scripts/run_langchain_countermem_pipeline.py",
        "--dataset",
        dataset,
        "--limit",
        str(limit),
        "--corpus-dir",
        str(corpus_dir),
        "--retriever",
        retriever,
        "--k",
        str(k),
        "--model",
        model,
        "--max-tokens",
        str(max_tokens),
        "--timeout",
        str(timeout),
        "--seed",
        str(seed),
        "--out",
        str(out_path),
    ]
    if retriever == "faiss":
        cmd += ["--faiss-dir", str(faiss_dir)]
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--datasets", nargs="*", default=["hotpotqa", "techqa", "pubmedqa"])
    ap.add_argument("--retrievers", nargs="*", default=["bm25", "faiss"])
    ap.add_argument("--corpus-dir", type=Path, default=Path("data/kb/txt_sample"))
    ap.add_argument("--faiss-dir", type=Path, default=Path("reports/faiss_kb_sample"))
    ap.add_argument("--model", type=str, default="qwen3:8b")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/end2end_suite"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for dataset in args.datasets:
        k = DATASET_DEFAULT_K[dataset]
        for retriever in args.retrievers:
            out_path = args.out_dir / f"end2end_{dataset}_{retriever}_k{k}_n{args.limit}.parquet"
            run_one(
                dataset=dataset,
                retriever=retriever,
                k=k,
                limit=args.limit,
                corpus_dir=args.corpus_dir,
                faiss_dir=args.faiss_dir,
                out_path=out_path,
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                seed=args.seed,
            )
            outputs.append(out_path)

    # Combine
    dfs = []
    for p in outputs:
        df = pd.read_parquet(p)
        df["run_file"] = p.name
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    combined_path = args.out_dir / f"end2end_combined_n{args.limit}.parquet"
    combined.to_parquet(combined_path, index=False)
    print(f"Wrote {combined_path} (rows={len(combined)})")


if __name__ == "__main__":
    main()

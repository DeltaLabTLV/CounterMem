#!/usr/bin/env python3
"""
Experiment 4 supplement: add DBSCAN clustering variant (RAGonite-style baseline).

Re-uses the existing per-row docs in `exp4_redundancy_{ds}.parquet` and adds:
  - dbscan_change: 1 - SAS(base, perturbed) where perturbed removes the largest DBSCAN cluster
  - dbscan_cluster_size, dbscan_n_clusters, has_redundant_dbscan

Single new LLM call per row × 2 datasets = ~300 API calls.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

from src.countermem.metrics import SemanticEvaluator, cluster_documents_dbscan, sas_similarity  # noqa: E402

# Pre-warm SBERT embedder in main thread to avoid race during ThreadPool init
_ = SemanticEvaluator.get_embedder()
_ = sas_similarity("hello", "world")  # Force model warm-up

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def claude(prompt: str, *, model: str = "claude-haiku-4-5", max_tokens: int = 256, timeout: int = 60) -> str:
    headers = {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    payload = {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "system": "You are a careful, grounded assistant. Answer ONLY using the provided context.",
    }
    r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    if r.status_code == 429:
        time.sleep(10)
        r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return (r.json()["content"][0]["text"] or "").strip()


def safe_call(prompt: str, model: str) -> Tuple[str, Optional[str]]:
    try:
        return claude(prompt, model=model), None
    except Exception as e:
        return "", str(e)


def build_prompt(question: str, docs: List[str]) -> str:
    blocks = [f"[Doc {i+1}]\n{d}" for i, d in enumerate(docs)]
    ctx = "\n\n".join(blocks) if blocks else "(no context)"
    return ("You are a grounded RAG assistant. Answer ONLY using the provided context. "
            "If context is insufficient or contradictory, say you don't know.\n\n"
            f"Question: {question}\n\nContext:\n{ctx}\n\nAnswer:")


def get_orig_docs(row: pd.Series, dataset: str) -> List[str]:
    """Reload original docs from RAGBench validation parquet using row_idx."""
    src = pd.read_parquet(REPO / "data" / "ragbench" / f"{dataset}_validation.parquet")
    src = src.sample(n=min(150, len(src)), random_state=0).reset_index(drop=True)
    return list(src.iloc[int(row["row_idx"])]["documents"]) if row["row_idx"] < len(src) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["techqa", "pubmedqa"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.4, help="DBSCAN eps (cosine distance threshold)")
    ap.add_argument("--model", default="claude-haiku-4-5")
    args = ap.parse_args()

    in_path = REPO / "reports" / "neurips" / f"exp4_redundancy_{args.dataset}.parquet"
    eps_tag = f"_eps{int(args.eps*10):02d}" if abs(args.eps - 0.4) > 1e-6 else ""
    out_path = REPO / "reports" / "neurips" / f"exp4_redundancy_{args.dataset}_with_dbscan{eps_tag}.parquet"

    df = pd.read_parquet(in_path)
    print(f"[{args.dataset}] loaded {len(df)} rows from {in_path.name}", file=sys.stderr)

    # Load original docs for each row
    src = pd.read_parquet(REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet")
    src = src.sample(n=min(150, len(src)), random_state=0).reset_index(drop=True)

    def _work(row_idx_pair):
        out_idx, row = row_idx_pair
        try:
            ridx = int(row["row_idx"])
            if ridx >= len(src):
                return out_idx, {"dbscan_change": float("nan"), "dbscan_cluster_size": 0, "dbscan_n_clusters": 0, "dbscan_max_cluster": 0, "has_redundant_dbscan": 0, "dbscan_error": "row_idx_out_of_range"}
            docs = list(src.iloc[ridx]["documents"])
            base = row.get("base_answer", "")
            if not docs or not base:
                return out_idx, {"dbscan_change": float("nan"), "dbscan_cluster_size": 0, "dbscan_n_clusters": 0, "dbscan_max_cluster": 0, "has_redundant_dbscan": 0, "dbscan_error": "no_docs_or_base"}
            clusters = cluster_documents_dbscan(docs, eps=args.eps)
            sizes = [len(c) for c in clusters]
            max_size = max(sizes) if sizes else 0
            has_red = int(any(s > 1 for s in sizes))
            target = sorted(clusters, key=len, reverse=True)[0] if clusters else []
            target_set = set(target)
            reduced = [d for d in docs if d not in target_set]
            question = row.get("question", "")
            if not question:
                # try to load from src
                question = str(src.iloc[ridx].get("question", ""))
            pert, err = safe_call(build_prompt(question, reduced), args.model)
            if err:
                return out_idx, {"dbscan_change": float("nan"), "dbscan_cluster_size": len(target), "dbscan_n_clusters": len(clusters), "dbscan_max_cluster": max_size, "has_redundant_dbscan": has_red, "dbscan_error": err}
            change = 1 - sas_similarity(base, pert)
            return out_idx, {
                "dbscan_change": float(change),
                "dbscan_cluster_size": len(target),
                "dbscan_n_clusters": len(clusters),
                "dbscan_max_cluster": int(max_size),
                "has_redundant_dbscan": has_red,
                "dbscan_perturbed_answer": pert[:500],
                "dbscan_error": None,
            }
        except Exception as e:
            return out_idx, {"dbscan_change": float("nan"), "dbscan_error": str(e)}

    # We'll need question column. Check first.
    has_question = "question" in df.columns
    print(f"has 'question' column: {has_question}", file=sys.stderr)

    results: Dict[int, Dict[str, Any]] = {}
    items = list(enumerate(df.iterrows()))
    items = [(i, row) for i, (_, row) in items]

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_work, it) for it in items]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.dataset}/dbscan"):
            out_idx, res = fut.result()
            results[out_idx] = res

    # Merge into df
    for col in ["dbscan_change", "dbscan_cluster_size", "dbscan_n_clusters", "dbscan_max_cluster", "has_redundant_dbscan", "dbscan_perturbed_answer", "dbscan_error"]:
        df[col] = [results[i].get(col, None) for i in range(len(df))]

    df.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}", file=sys.stderr)
    print(f"\nMeans (overall, {args.dataset}):", file=sys.stderr)
    print(f"  dbscan_change: {df['dbscan_change'].astype(float).mean():.3f}", file=sys.stderr)
    if "has_redundant" in df.columns:
        red = df[df["has_redundant"] == 1]
        print(f"\nMeans on redundant subset (n={len(red)}):", file=sys.stderr)
        print(f"  dbscan_change: {red['dbscan_change'].astype(float).mean():.3f}", file=sys.stderr)
        print(f"  semantic_change: {red['semantic_change'].astype(float).mean():.3f}", file=sys.stderr)
        print(f"  jaccard_change: {red['jaccard_change'].astype(float).mean():.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()

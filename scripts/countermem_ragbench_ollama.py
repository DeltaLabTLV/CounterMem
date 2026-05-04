#!/usr/bin/env python3
"""
Run CounterMem-style counterfactual checks on ragbench rows using an Ollama OpenAI-compatible model.
Updated for SIGIR to support Semantic Clustering and Cross-Encoder Similarity.

Metrics per example:
  - base_answer: model output on provided documents
  - base_quality: semantic similarity vs provided reference answer
  - pls: similarity(base_answer, null_answer)
  - avg_rss: average redundancy stability when removing clusters of evidence
  - nr: similarity(base_answer, noisy_answer) after injecting a foreign document
  - attrib_reliability: (1 - pls + avg_rss + nr) / 3

Usage:
  python3 scripts/countermem_ragbench_ollama.py \
    --data data/ragbench/ragbench_all.parquet \
    --config techqa --split test --limit 10 \
    --use-semantic \
    --out reports/countermem_techqa_test_semantic.parquet
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence

import pandas as pd
import requests
from dotenv import load_dotenv

# Load environment variables from .env
# Looks for .env at the repo root (one level above scripts/)
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    print(f"Loaded .env from {env_path}", file=sys.stderr)
else:
    # Fall back to the current working directory
    load_dotenv()

# Import our new rigorous metrics
# Ensure src is in path
sys.path.append(str(Path(__file__).parent.parent))
from src.countermem.metrics import (
    semantic_similarity, 
    cluster_documents_semantic, 
    overlap_f1, 
    cluster_documents_legacy
)

# ---------------- Prompting ---------------- #

def build_prompt(question: str, documents: List[str]) -> str:
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )

def chat_completion(base_url: str, model: str, prompt: str, timeout: int = 120, retries: int = 3, api_key: str = None) -> str:
    """
    Support both Ollama (OpenAI-compatible) and Claude API.
    """
    # Claude API detection
    is_claude = "api.anthropic.com" in base_url or model.startswith("claude")
    
    if is_claude:
        # Claude API format
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key or os.getenv("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        payload = {
            "model": model if model.startswith("claude") else "claude-3-haiku-20240307",
            "max_tokens": 512,
            "temperature": 0,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "system": "You are a careful, grounded assistant. Answer ONLY using the provided context."
        }
    else:
        # Ollama/OpenAI-compatible format
        url = base_url.rstrip("/") + "/v1/chat/completions"
        headers = {}
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": prompt},
            ],
        }
    
    for attempt in range(retries):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            
            if is_claude:
                return data["content"][0]["text"].strip()
            else:
                return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == retries - 1:
                print(f"Error calling LLM: {e}", file=sys.stderr)
                return ""
            time.sleep(1)
    return ""

# ---------------- Evaluation ---------------- #

def evaluate_row(
    row, 
    base_url: str, 
    model: str, 
    noisy_doc: str | None, 
    max_docs: int,
    use_semantic: bool = False,
    api_key: str = None
) -> dict:
    
    # Choose metric functions based on flag
    sim_fn = semantic_similarity if use_semantic else overlap_f1
    cluster_fn = cluster_documents_semantic if use_semantic else cluster_documents_legacy
    cluster_thresh = 0.75 if use_semantic else 0.55

    docs = list(row["documents"])[:max_docs]
    question = row["question"]

    # 1. Base Answer
    base_prompt = build_prompt(question, docs)
    base_answer = chat_completion(base_url, model, base_prompt, api_key=api_key)
    base_quality = sim_fn(base_answer, row.get("response", ""))

    # 2. Parametric Leakage Probe (Delete-All)
    null_prompt = build_prompt(question, [])
    null_answer = chat_completion(base_url, model, null_prompt, api_key=api_key)
    pls = sim_fn(base_answer, null_answer)

    # 3. Redundancy Stability (Cluster Knockout)
    rss_scores: List[float] = []
    
    # Critical: Cluster documents first
    clusters = cluster_fn(docs, threshold=cluster_thresh)
    
    for cluster in clusters:
        # Knockout: Remove ALL docs in this cluster
        reduced_docs = [d for d in docs if d not in cluster]
        
        prompt = build_prompt(question, reduced_docs)
        pert_answer = chat_completion(base_url, model, prompt, api_key=api_key)
        
        # Stability = Similarity(Original, Perturbed)
        # If redundancy works, this should be HIGH (1.0).
        # We define RSS as the stability itself.
        stability = sim_fn(base_answer, pert_answer)
        rss_scores.append(stability)
        
    avg_rss = sum(rss_scores) / len(rss_scores) if rss_scores else 0.0

    # 4. Noise Robustness
    noisy_docs = docs + ([noisy_doc] if noisy_doc else [])
    # Shuffle noise in? Usually appended is fine for test, but shuffling is harder.
    # We append for consistency with paper description.
    noise_prompt = build_prompt(question, noisy_docs)
    noisy_answer = chat_completion(base_url, model, noise_prompt, api_key=api_key)
    nr = sim_fn(base_answer, noisy_answer)

    # 5. Aggregate
    # PLS should be LOW, RSS HIGH, NR HIGH.
    attrib_reliability = ( (1 - pls) + avg_rss + nr ) / 3

    return {
        "base_answer": base_answer,
        "base_quality": base_quality,
        "null_answer": null_answer,
        "pls": pls,
        "avg_rss": avg_rss,
        "nr": nr,
        "attrib_reliability": attrib_reliability,
        "num_clusters": len(clusters)
    }

def pick_noise_docs(df: pd.DataFrame, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    pool: List[str] = []
    # Collect a pool of documents from other examples
    for docs in df["documents"]:
        if isinstance(docs, list) and docs:
            pool.append(docs[0])
    rng.shuffle(pool)
    return pool

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Parquet file with ragbench rows.")
    parser.add_argument("--config", type=str, default=None, help="Filter by config (e.g., 'hotpotqa').")
    parser.add_argument("--split", type=str, default=None, help="Filter by split.")
    parser.add_argument("--limit", type=int, default=10, help="Max rows to evaluate.")
    parser.add_argument("--max-docs", type=int, default=5, help="Max documents per query.")
    parser.add_argument("--out", type=Path, default=Path("reports/countermem_eval.parquet"))
    parser.add_argument("--use-semantic", action="store_true", help="Use SBERT and Cross-Encoders (Slow but Accurate).")
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("RAGOPS_LLM_MODEL", "qwen3:8b"),
        help="Model name (Ollama or Claude, e.g., 'claude-3-haiku-20240307').",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("ANTHROPIC_API_KEY"),
        help="API key for Claude (if using Claude API).",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save checkpoint every N examples.",
    )
    args = parser.parse_args()

    # Load Data
    try:
        df = pd.read_parquet(args.data)
    except Exception as e:
        print(f"Error reading data: {e}", file=sys.stderr)
        sys.exit(1)

    if args.config:
        df = df[df["config"] == args.config]
    if args.split:
        df = df[df["split"] == args.split]
    
    # Handle sampling
    if args.limit and len(df) > args.limit:
        df = df.sample(args.limit, random_state=42)
        
    if df.empty:
        print("No rows match the filters.", file=sys.stderr)
        sys.exit(1)

    print(f"Starting evaluation on {len(df)} rows. Model: {args.model}, Semantic: {args.use_semantic}")

    noise_pool = pick_noise_docs(df)
    results = []
    
    # Progress bar if tqdm available
    try:
        from tqdm import tqdm
        iterator = tqdm(df.iterrows(), total=len(df))
    except ImportError:
        iterator = df.iterrows()

    for idx, (row_idx, row) in enumerate(iterator):
        noise_doc = noise_pool[(idx + 1) % len(noise_pool)] if noise_pool else None
        
        try:
            metrics = evaluate_row(
                row, 
                args.base_url, 
                args.model, 
                noise_doc, 
                args.max_docs,
                use_semantic=args.use_semantic,
                api_key=args.api_key
            )
        except Exception as exc:
            print(f"\nError processing row {idx}: {exc}", file=sys.stderr)
            metrics = {
                "base_answer": f"[error] {exc}",
                "base_quality": 0.0,
                "null_answer": "",
                "pls": 1.0, # Assume worst case
                "avg_rss": 0.0,
                "nr": 0.0,
                "attrib_reliability": 0.0,
            }
        
        merged = row.to_dict()
        merged.update(metrics)
        results.append(merged)
        
        # Checkpoint: save every N examples
        if (idx + 1) % args.checkpoint_interval == 0:
            checkpoint_path = args.out.with_suffix('.checkpoint.parquet')
            out_df = pd.DataFrame(results)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(checkpoint_path, index=False)
            print(f"\n[Checkpoint] Saved {len(results)} results to {checkpoint_path}", file=sys.stderr)

    out_df = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"\nSaved {len(out_df)} rows with CounterMem metrics to {args.out}")

    # Aggregate stats
    cols = ["base_quality", "pls", "avg_rss", "nr", "attrib_reliability"]
    agg = out_df[cols].mean()
    std = out_df[cols].std()
    
    print("\n=== Final CounterMem Results ===")
    for k in cols:
        print(f"{k:20s}: {agg[k]:.3f} ± {std[k]:.3f}")

if __name__ == "__main__":
    main()

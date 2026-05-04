#!/usr/bin/env python3
"""
Ablation study: Cluster-aware RSS vs Vanilla Leave-One-Out.

This script compares two approaches to computing Redundancy Stability Score:
1. Cluster-aware RSS: Documents are clustered first, then LOO within each cluster
2. Vanilla LOO RSS: Each document is treated as a singleton (standard leave-one-out)

The hypothesis is that cluster-aware RSS provides more meaningful stability signals
when documents contain redundant/overlapping information.

Usage:
  python3 scripts/ablation_cluster_vs_vanilla.py \
    --data data/ragbench/ragbench_all.parquet \
    --config hotpotqa --split validation --limit 50 \
    --out reports/ablation_rss_hotpotqa.parquet
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

# Загрузить переменные окружения из .env файла
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def overlap_f1(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    common = len(sa & sb)
    if common == 0:
        return 0.0
    precision = common / len(sa)
    recall = common / len(sb)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def jaccard(a: str, b: str) -> float:
    sa, sb = set(_tokenize(a)), set(_tokenize(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def cluster_docs(docs: Sequence[str], threshold: float = 0.55) -> List[List[str]]:
    """Cluster documents using Jaccard similarity (greedy)."""
    clusters: List[List[str]] = []
    for d in docs:
        placed = False
        for c in clusters:
            if any(jaccard(d, other) >= threshold for other in c):
                c.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])
    return clusters


def build_prompt(question: str, documents: Sequence[str]) -> str:
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: int = 120,
    max_tokens: Optional[int] = None,
    api_key: Optional[str] = None,
) -> str:
    is_claude = "api.anthropic.com" in base_url or model.startswith("claude")
    if is_claude:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key or os.getenv("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model if model.startswith("claude") else "claude-3-haiku-20240307",
            "temperature": 0,
            "max_tokens": int(max_tokens or 512),
            "messages": [{"role": "user", "content": prompt}],
            "system": "You are a careful, grounded assistant.",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"].strip()

    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": prompt},
        ],
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def safe_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: int,
    max_tokens: Optional[int],
    api_key: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    try:
        return (
            chat_completion(base_url, model, prompt, timeout=timeout, max_tokens=max_tokens, api_key=api_key),
            None,
        )
    except Exception as exc:
        return "", str(exc)


@dataclass
class AblationResult:
    """Results comparing cluster-aware vs vanilla LOO."""
    eval_model: str
    base_answer: str
    base_quality: float
    # Cluster-aware RSS (our approach)
    rss_clustered: float
    num_clusters: int
    avg_cluster_size: float
    # Vanilla LOO RSS (baseline)
    rss_vanilla: float
    num_docs: int
    # Difference
    rss_delta: float  # clustered - vanilla
    error: str = ""


def compute_rss_clustered(
    question: str,
    docs: List[str],
    base_answer: str,
    cluster_threshold: float,
    base_url: str,
    model: str,
    timeout: int,
    max_tokens: Optional[int],
    api_key: Optional[str],
) -> Tuple[float, int, float, List[str]]:
    """Compute RSS using cluster-aware approach."""
    errors: List[str] = []
    clusters = cluster_docs(docs, threshold=cluster_threshold)

    rss_scores: List[float] = []
    for cluster in clusters:
        per_doc_deltas: List[float] = []
        for d in cluster:
            reduced = [doc for doc in docs if doc != d]
            pert, err = safe_chat_completion(
                base_url, model, build_prompt(question, reduced),
                timeout=timeout, max_tokens=max_tokens, api_key=api_key
            )
            if err:
                errors.append(err)
                continue
            delta = 1 - overlap_f1(base_answer, pert)
            per_doc_deltas.append(delta)
        if per_doc_deltas:
            rss = 1 - sum(per_doc_deltas) / len(per_doc_deltas)
            rss_scores.append(max(0.0, min(1.0, rss)))

    avg_rss = sum(rss_scores) / len(rss_scores) if rss_scores else 0.0
    avg_cluster_size = sum(len(c) for c in clusters) / len(clusters) if clusters else 0.0

    return avg_rss, len(clusters), avg_cluster_size, errors


def compute_rss_vanilla(
    question: str,
    docs: List[str],
    base_answer: str,
    base_url: str,
    model: str,
    timeout: int,
    max_tokens: Optional[int],
    api_key: Optional[str],
) -> Tuple[float, List[str]]:
    """Compute RSS using vanilla leave-one-out (no clustering)."""
    errors: List[str] = []
    deltas: List[float] = []

    for d in docs:
        reduced = [doc for doc in docs if doc != d]
        pert, err = safe_chat_completion(
            base_url, model, build_prompt(question, reduced),
            timeout=timeout, max_tokens=max_tokens, api_key=api_key
        )
        if err:
            errors.append(err)
            continue
        delta = 1 - overlap_f1(base_answer, pert)
        deltas.append(delta)

    rss = 1 - sum(deltas) / len(deltas) if deltas else 0.0
    return max(0.0, min(1.0, rss)), errors


def evaluate_row(
    row: dict,
    *,
    base_url: str,
    model: str,
    api_key: Optional[str],
    max_docs: int,
    cluster_threshold: float,
    timeout: int,
    max_tokens: Optional[int],
) -> AblationResult:
    question = str(row["question"])
    docs_raw = row.get("documents", None)
    docs = list(docs_raw)[:max_docs] if docs_raw is not None else []

    errors: List[str] = []

    # Get base answer
    base_answer, err = safe_chat_completion(
        base_url, model, build_prompt(question, docs),
        timeout=timeout, max_tokens=max_tokens, api_key=api_key
    )
    if err:
        errors.append(f"base:{err}")

    ref = str(row.get("response") or "")
    base_quality = overlap_f1(base_answer, ref)

    # Compute cluster-aware RSS
    rss_clustered, num_clusters, avg_cluster_size, errs1 = compute_rss_clustered(
        question, docs, base_answer, cluster_threshold,
        base_url, model, timeout, max_tokens, api_key
    )
    errors.extend(errs1)

    # Compute vanilla LOO RSS
    rss_vanilla, errs2 = compute_rss_vanilla(
        question, docs, base_answer,
        base_url, model, timeout, max_tokens, api_key
    )
    errors.extend(errs2)

    return AblationResult(
        eval_model=model,
        base_answer=base_answer,
        base_quality=base_quality,
        rss_clustered=rss_clustered,
        num_clusters=num_clusters,
        avg_cluster_size=avg_cluster_size,
        rss_vanilla=rss_vanilla,
        num_docs=len(docs),
        rss_delta=rss_clustered - rss_vanilla,
        error=" | ".join(errors)[:2000] if errors else "",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=6)
    parser.add_argument("--cluster-threshold", type=float, default=0.55)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("reports/ablation_rss.parquet"))
    parser.add_argument("--base-url", type=str, default=os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--model", type=str, default=os.getenv("RAGOPS_LLM_MODEL", "qwen3:8b"))
    parser.add_argument("--api-key", type=str, default=os.getenv("ANTHROPIC_API_KEY", ""))
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if args.config:
        df = df[df["config"] == args.config]
    if args.split:
        df = df[df["split"] == args.split]
    if args.offset:
        df = df.iloc[args.offset:]
    if args.limit:
        df = df.head(args.limit)

    if df.empty:
        print("No rows match the filters.", file=sys.stderr)
        sys.exit(1)

    results: List[Dict[str, Any]] = []
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            res = evaluate_row(
                row.to_dict(),
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key or None,
                max_docs=args.max_docs,
                cluster_threshold=args.cluster_threshold,
                timeout=args.timeout,
                max_tokens=args.max_tokens,
            )
            merged = row.to_dict()
            merged.update(res.__dict__)
            results.append(merged)
        except Exception as exc:
            merged = row.to_dict()
            merged["error"] = str(exc)
            results.append(merged)

        if (i + 1) % 5 == 0:
            print(f"Processed {i+1}/{len(df)} rows...", file=sys.stderr)

    out_df = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Saved {len(out_df)} rows to {args.out}")

    # Summary statistics
    print("\n=== ABLATION RESULTS ===")
    print(f"Dataset: {args.config or 'all'} / {args.split or 'all'}")
    print(f"Samples: {len(out_df)}")
    print(f"Cluster threshold: {args.cluster_threshold}")
    print()
    print(f"RSS Clustered (mean): {out_df['rss_clustered'].mean():.3f}")
    print(f"RSS Vanilla   (mean): {out_df['rss_vanilla'].mean():.3f}")
    print(f"RSS Delta     (mean): {out_df['rss_delta'].mean():.3f}")
    print(f"Avg clusters per row: {out_df['num_clusters'].mean():.2f}")
    print(f"Avg cluster size:     {out_df['avg_cluster_size'].mean():.2f}")
    print(f"Avg docs per row:     {out_df['num_docs'].mean():.2f}")


if __name__ == "__main__":
    main()

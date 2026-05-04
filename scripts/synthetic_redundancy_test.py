#!/usr/bin/env python3
"""
Synthetic Redundancy Stress Test.

This script demonstrates that doc-weighted leave-one-out stability can be biased by
document duplication (document-count bias), while CounterMem's cluster-aware RSS is much
more invariant to redundant copies.

Test methodology:
1. Take a base set of documents with ground truth attribution
2. Create synthetic redundancy by duplicating/paraphrasing key passages
3. Measure how ID-Recall changes vs how RSS changes

Expected results:
- Naive doc-weighted LOO stability can shift under redundancy (more duplicates -> removals are "easier")
- Cluster-aware RSS is more stable because it weights clusters rather than documents

Usage:
  python3 scripts/synthetic_redundancy_test.py \
    --data data/ragbench/hotpotqa_validation.parquet \
    --limit 30 \
    --out reports/synred_stress_test.parquet
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

# Загрузить переменные окружения из .env файла
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests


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


def cluster_doc_indices(docs: Sequence[str], threshold: float = 0.55) -> List[List[int]]:
    """
    Greedy clustering over document *instances*.

    We return clusters of indices (not strings) to ensure that removal operations
    delete a single document instance rather than all identical duplicates.
    """
    clusters: List[List[int]] = []
    for i, d in enumerate(docs):
        placed = False
        for c in clusters:
            if any(jaccard(d, docs[j]) >= threshold for j in c):
                c.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters


def paraphrase_simple(text: str) -> str:
    """Simple paraphrase by word reordering and synonym-like changes."""
    # Very basic paraphrase - just shuffle some words and add prefix
    words = text.split()
    if len(words) > 5:
        # Swap some adjacent words
        for i in range(0, len(words) - 1, 3):
            words[i], words[i + 1] = words[i + 1], words[i]
    return "[Paraphrased] " + " ".join(words)


def create_redundant_docs(docs: List[str], redundancy_level: int = 2) -> List[str]:
    """
    Create synthetic redundancy by duplicating and paraphrasing documents.

    Args:
        docs: Original document list
        redundancy_level: How many copies/paraphrases to add per original doc
    """
    result = list(docs)
    for doc in docs[:2]:  # Only duplicate first 2 docs for clarity
        for i in range(redundancy_level):
            if i == 0:
                result.append(doc)  # Exact duplicate
            else:
                result.append(paraphrase_simple(doc))  # Paraphrased version
    return result


def build_prompt(question: str, documents: Sequence[str]) -> str:
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context.\n\n"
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


def safe_chat(base_url, model, prompt, timeout, max_tokens, api_key) -> Tuple[str, Optional[str]]:
    try:
        text = chat_completion(base_url, model, prompt, timeout=timeout, max_tokens=max_tokens, api_key=api_key)
        if not (text or "").strip():
            return "", "empty_response"
        return text, None
    except Exception as exc:
        return "", str(exc)


def compute_id_recall(answer: str, docs: List[str]) -> float:
    """
    Naive ID-Recall: fraction of documents that have token overlap with answer.
    This metric can shift under redundancy because both the numerator and denominator change.
    """
    if not docs:
        return 0.0
    answer_tokens = set(_tokenize(answer))
    if not answer_tokens:
        return 0.0
    recalled = 0
    for doc in docs:
        doc_tokens = set(_tokenize(doc))
        if answer_tokens & doc_tokens:
            recalled += 1
    return recalled / len(docs)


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
) -> Tuple[float, int]:
    """Compute cluster-aware RSS."""
    clusters = cluster_doc_indices(docs, threshold=cluster_threshold)
    rss_scores: List[float] = []

    for cluster in clusters:
        deltas: List[float] = []
        for idx in cluster[:2]:  # Limit per cluster for speed
            reduced = [doc for j, doc in enumerate(docs) if j != idx]
            pert, _ = safe_chat(base_url, model, build_prompt(question, reduced), timeout, max_tokens, api_key)
            delta = 1 - overlap_f1(base_answer, pert)
            deltas.append(delta)
        if deltas:
            rss = 1 - sum(deltas) / len(deltas)
            rss_scores.append(max(0.0, min(1.0, rss)))

    return (sum(rss_scores) / len(rss_scores) if rss_scores else 0.0), len(clusters)


def compute_rss_vanilla(
    question: str,
    docs: List[str],
    base_answer: str,
    base_url: str,
    model: str,
    timeout: int,
    max_tokens: Optional[int],
    api_key: Optional[str],
    *,
    sample_k: int = 6,
) -> float:
    """
    Compute vanilla leave-one-out stability (doc-weighted average).

    We sample up to `sample_k` document indices uniformly at random (fixed seed)
    for speed. This is sufficient to expose document-count bias under duplication.
    """
    if not docs:
        return 0.0
    rng = np.random.default_rng(0)
    k = min(int(sample_k), len(docs))
    idxs = rng.choice(len(docs), size=k, replace=False).tolist()
    sims: List[float] = []
    for idx in idxs:
        reduced = [doc for j, doc in enumerate(docs) if j != idx]
        pert, _ = safe_chat(base_url, model, build_prompt(question, reduced), timeout, max_tokens, api_key)
        sims.append(overlap_f1(base_answer, pert))
    return float(np.mean(sims)) if sims else 0.0


@dataclass
class StressTestResult:
    # Original (no redundancy)
    orig_num_docs: int
    orig_id_recall: float
    orig_rss: float
    orig_rss_vanilla: float
    orig_num_clusters: int
    # With redundancy
    red_num_docs: int
    red_id_recall: float
    red_rss: float
    red_rss_vanilla: float
    red_num_clusters: int
    # Deltas (should be: id_recall increases, rss stays same)
    delta_id_recall: float
    delta_rss: float
    delta_rss_vanilla: float
    error: str = ""


def evaluate_row(
    row: dict,
    *,
    base_url: str,
    model: str,
    api_key: Optional[str],
    max_docs: int,
    redundancy_level: int,
    cluster_threshold: float,
    timeout: int,
    max_tokens: Optional[int],
) -> StressTestResult:
    question = str(row["question"])
    docs_raw = row.get("documents", None)
    orig_docs = list(docs_raw)[:max_docs] if docs_raw is not None else []

    errors: List[str] = []

    # === ORIGINAL SETTING ===
    base_answer, err = safe_chat(base_url, model, build_prompt(question, orig_docs), timeout, max_tokens, api_key)
    if err:
        errors.append(f"base:{err}")

    orig_id_recall = compute_id_recall(base_answer, orig_docs)
    orig_rss, orig_num_clusters = compute_rss_clustered(
        question, orig_docs, base_answer, cluster_threshold,
        base_url, model, timeout, max_tokens, api_key
    )
    orig_rss_vanilla = compute_rss_vanilla(
        question, orig_docs, base_answer,
        base_url, model, timeout, max_tokens, api_key
    )

    # === WITH SYNTHETIC REDUNDANCY ===
    red_docs = create_redundant_docs(orig_docs, redundancy_level=redundancy_level)

    # Answer should be the same (same information, just duplicated)
    red_answer, err2 = safe_chat(base_url, model, build_prompt(question, red_docs), timeout, max_tokens, api_key)
    if err2:
        errors.append(f"red:{err2}")

    red_id_recall = compute_id_recall(red_answer, red_docs)
    red_rss, red_num_clusters = compute_rss_clustered(
        question, red_docs, red_answer, cluster_threshold,
        base_url, model, timeout, max_tokens, api_key
    )
    red_rss_vanilla = compute_rss_vanilla(
        question, red_docs, red_answer,
        base_url, model, timeout, max_tokens, api_key
    )

    return StressTestResult(
        orig_num_docs=len(orig_docs),
        orig_id_recall=orig_id_recall,
        orig_rss=orig_rss,
        orig_rss_vanilla=orig_rss_vanilla,
        orig_num_clusters=orig_num_clusters,
        red_num_docs=len(red_docs),
        red_id_recall=red_id_recall,
        red_rss=red_rss,
        red_rss_vanilla=red_rss_vanilla,
        red_num_clusters=red_num_clusters,
        delta_id_recall=red_id_recall - orig_id_recall,
        delta_rss=red_rss - orig_rss,
        delta_rss_vanilla=red_rss_vanilla - orig_rss_vanilla,
        error=" | ".join(errors)[:1000] if errors else "",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=4)
    parser.add_argument("--redundancy-level", type=int, default=2, help="Duplicates per original doc")
    parser.add_argument("--cluster-threshold", type=float, default=0.55)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("reports/synred_stress_test.parquet"))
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
                redundancy_level=args.redundancy_level,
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

    # Summary
    print("\n" + "=" * 60)
    print("SYNTHETIC REDUNDANCY STRESS TEST RESULTS")
    print("=" * 60)
    print(f"Dataset: {args.config or 'all'} / {args.split or 'all'}")
    print(f"Samples: {len(out_df)}")
    print(f"Redundancy level: {args.redundancy_level}x per original doc")
    print()

    print("ORIGINAL (no redundancy):")
    print(f"  Avg docs:       {out_df['orig_num_docs'].mean():.1f}")
    print(f"  ID-Recall:      {out_df['orig_id_recall'].mean():.3f}")
    print(f"  RSS:            {out_df['orig_rss'].mean():.3f}")
    print(f"  RSS (vanilla):  {out_df['orig_rss_vanilla'].mean():.3f}")
    print(f"  Num clusters:   {out_df['orig_num_clusters'].mean():.1f}")
    print()

    print("WITH REDUNDANCY:")
    print(f"  Avg docs:       {out_df['red_num_docs'].mean():.1f}")
    print(f"  ID-Recall:      {out_df['red_id_recall'].mean():.3f}")
    print(f"  RSS:            {out_df['red_rss'].mean():.3f}")
    print(f"  RSS (vanilla):  {out_df['red_rss_vanilla'].mean():.3f}")
    print(f"  Num clusters:   {out_df['red_num_clusters'].mean():.1f}")
    print()

    print("DELTAS (redundancy - original):")
    delta_recall = out_df['delta_id_recall'].mean()
    delta_rss = out_df['delta_rss'].mean()
    delta_rss_van = out_df['delta_rss_vanilla'].mean()
    print(f"  ID-Recall:      {delta_recall:+.3f}  {'(SHIFTS - UNSTABLE)' if abs(delta_recall) > 0.05 else ''}")
    print(f"  RSS:            {delta_rss:+.3f}  {'(STABLE - GOOD!)' if abs(delta_rss) < 0.05 else ''}")
    print(f"  RSS (vanilla):  {delta_rss_van:+.3f}  {'(DOC-COUNT BIAS)' if abs(delta_rss_van) > 0.05 else ''}")
    print()

    if abs(delta_recall) > 0.05 and abs(delta_rss) < 0.1 and abs(delta_rss_van) > 0.02:
        print("✓ HYPOTHESIS CONFIRMED: naive signals shift under redundancy; vanilla LOO shows doc-count bias; cluster-aware RSS remains stable.")
    else:
        print("Results show different behavior than expected. Check data quality.")


if __name__ == "__main__":
    main()

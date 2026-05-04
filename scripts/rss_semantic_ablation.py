#!/usr/bin/env python3
"""
RSS Ablation: Compare cluster-aware vs vanilla LOO with SEMANTIC clustering.

This demonstrates that:
1. Semantic clustering finds real redundancy (unlike token-Jaccard)
2. Cluster-aware RSS differs from vanilla RSS when redundancy exists
3. Cluster-aware RSS is more meaningful (removing one redundant doc shouldn't hurt)

Usage:
  python3 scripts/rss_semantic_ablation.py \
    --dataset hotpotqa --limit 50 \
    --out reports/rss_semantic_ablation.parquet
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def overlap_f1(a: str, b: str) -> float:
    """Token overlap F1 similarity."""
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


def semantic_cluster_docs(
    docs: List[str],
    embeddings: np.ndarray,
    threshold: float = 0.6
) -> List[List[int]]:
    """Cluster documents by semantic similarity, return list of doc indices per cluster."""
    n = len(docs)
    if n == 0:
        return []

    sim = cosine_similarity(embeddings)

    parent = list(range(n))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    return list(clusters.values())


def jaccard_cluster_docs(docs: List[str], threshold: float = 0.55) -> List[List[int]]:
    """Cluster documents by token-Jaccard similarity."""
    n = len(docs)
    if n == 0:
        return []

    def jaccard(a, b):
        sa = set(_tokenize(a))
        sb = set(_tokenize(b))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / len(sa | sb)

    parent = list(range(n))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(docs[i], docs[j]) >= threshold:
                union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    return list(clusters.values())


def build_prompt(question: str, documents: Sequence[str]) -> str:
    """Build RAG prompt."""
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def ollama_completion(prompt: str, model: str = "qwen3:8b") -> str:
    """Call Ollama for completion."""
    last_exc: Optional[Exception] = None
    # Qwen3 can spend a lot of tokens on hidden reasoning; keep num_predict generous
    # to avoid empty `response` fields.
    for attempt, num_predict in enumerate([1024, 2048], start=1):
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": num_predict},
                },
                timeout=300,
            )
            resp.raise_for_status()
            text = (resp.json().get("response", "") or "").strip()
            if text:
                return text
        except Exception as exc:
            last_exc = exc
    return f"ERROR: {last_exc}" if last_exc else "ERROR: empty_response"


@dataclass
class RSSResult:
    base_answer: str
    rss_semantic: float  # Cluster-aware RSS with semantic clustering
    rss_jaccard: float   # Cluster-aware RSS with Jaccard clustering
    rss_vanilla: float   # Vanilla LOO (all singletons)
    num_docs: int
    num_semantic_clusters: int
    num_jaccard_clusters: int
    max_semantic_cluster: int
    max_jaccard_cluster: int


def compute_rss_for_sample(
    question: str,
    docs: List[str],
    embeddings: np.ndarray,
    model: str,
    semantic_threshold: float = 0.6,
    jaccard_threshold: float = 0.55,
) -> Optional[RSSResult]:
    """Compute all RSS variants for a single sample."""

    # Get base answer
    base_prompt = build_prompt(question, docs)
    base_answer = ollama_completion(base_prompt, model)

    # Guardrails: empty responses can happen (e.g., due to hidden reasoning budgets).
    # Treat them as failures so they don't silently inflate overlap_f1("", "") = 1.0.
    if base_answer.startswith("ERROR") or not base_answer.strip():
        return None

    # Get clusters
    semantic_clusters = semantic_cluster_docs(docs, embeddings, semantic_threshold)
    jaccard_clusters = jaccard_cluster_docs(docs, jaccard_threshold)

    # Compute deletion answers for each document
    deletion_sims = []
    for i in range(len(docs)):
        remaining_docs = [d for j, d in enumerate(docs) if j != i]
        del_prompt = build_prompt(question, remaining_docs)
        del_answer = ollama_completion(del_prompt, model)
        if del_answer.startswith("ERROR") or not del_answer.strip():
            return None
        sim = overlap_f1(base_answer, del_answer)
        deletion_sims.append(sim)

    # Vanilla RSS: average similarity across all deletions
    rss_vanilla = np.mean(deletion_sims)

    # Semantic cluster-aware RSS: average over clusters, sampling one doc per cluster
    # For each cluster, we take the mean similarity when removing any doc from that cluster
    cluster_sims_semantic = []
    for cluster in semantic_clusters:
        cluster_mean = np.mean([deletion_sims[i] for i in cluster])
        cluster_sims_semantic.append(cluster_mean)
    rss_semantic = np.mean(cluster_sims_semantic) if cluster_sims_semantic else 0.0

    # Jaccard cluster-aware RSS
    cluster_sims_jaccard = []
    for cluster in jaccard_clusters:
        cluster_mean = np.mean([deletion_sims[i] for i in cluster])
        cluster_sims_jaccard.append(cluster_mean)
    rss_jaccard = np.mean(cluster_sims_jaccard) if cluster_sims_jaccard else 0.0

    return RSSResult(
        base_answer=base_answer,
        rss_semantic=rss_semantic,
        rss_jaccard=rss_jaccard,
        rss_vanilla=rss_vanilla,
        num_docs=len(docs),
        num_semantic_clusters=len(semantic_clusters),
        num_jaccard_clusters=len(jaccard_clusters),
        max_semantic_cluster=max(len(c) for c in semantic_clusters) if semantic_clusters else 0,
        max_jaccard_cluster=max(len(c) for c in jaccard_clusters) if jaccard_clusters else 0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "techqa", "pubmedqa"])
    parser.add_argument("--limit", type=int, default=50, help="Number of samples to process")
    parser.add_argument("--model", default="qwen3:8b-instruct-q4_K_M", help="Ollama model")
    parser.add_argument("--semantic-threshold", type=float, default=0.6)
    parser.add_argument("--jaccard-threshold", type=float, default=0.55)
    parser.add_argument("--out", default="reports/rss_semantic_ablation.parquet")
    args = parser.parse_args()

    # Load data
    data_path = f"data/ragbench/{args.dataset}_validation.parquet"
    print(f"Loading {data_path}...")
    df = pd.read_parquet(data_path)

    if args.limit:
        df = df.head(args.limit)

    print(f"Processing {len(df)} samples")

    # Load embedding model
    print("Loading sentence-transformer...")
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')

    # Pre-encode all documents
    print("Encoding documents...")
    all_docs = []
    doc_indices = []
    for idx, row in df.iterrows():
        docs = row['documents']
        start = len(all_docs)
        all_docs.extend(docs)
        end = len(all_docs)
        doc_indices.append((start, end))

    all_embeddings = embed_model.encode(all_docs, show_progress_bar=True, batch_size=64)

    # Process each sample
    results = []
    errors = 0

    for row_idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing RSS"):
        question = row['question']
        docs = row['documents']
        start, end = doc_indices[row_idx]
        embeddings = all_embeddings[start:end]

        result = compute_rss_for_sample(
            question=question,
            docs=docs,
            embeddings=embeddings,
            model=args.model,
            semantic_threshold=args.semantic_threshold,
            jaccard_threshold=args.jaccard_threshold,
        )

        if result is None:
            errors += 1
            continue

        results.append({
            'row_idx': row_idx,
            'question': question,
            'base_answer': result.base_answer,
            'rss_semantic': result.rss_semantic,
            'rss_jaccard': result.rss_jaccard,
            'rss_vanilla': result.rss_vanilla,
            'num_docs': result.num_docs,
            'num_semantic_clusters': result.num_semantic_clusters,
            'num_jaccard_clusters': result.num_jaccard_clusters,
            'max_semantic_cluster': result.max_semantic_cluster,
            'max_jaccard_cluster': result.max_jaccard_cluster,
        })

    # Save results
    results_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results_df.to_parquet(args.out)

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {args.dataset} (n={len(results)}, errors={errors})")
    print(f"{'='*60}")

    print(f"\nClustering Statistics:")
    print(f"  Semantic (τ={args.semantic_threshold}):")
    print(f"    Avg clusters: {results_df['num_semantic_clusters'].mean():.2f}")
    print(f"    Avg max cluster size: {results_df['max_semantic_cluster'].mean():.2f}")
    has_sem_red = (results_df['max_semantic_cluster'] > 1).mean() * 100
    print(f"    Samples with redundancy: {has_sem_red:.1f}%")

    print(f"\n  Jaccard (τ={args.jaccard_threshold}):")
    print(f"    Avg clusters: {results_df['num_jaccard_clusters'].mean():.2f}")
    print(f"    Avg max cluster size: {results_df['max_jaccard_cluster'].mean():.2f}")
    has_jac_red = (results_df['max_jaccard_cluster'] > 1).mean() * 100
    print(f"    Samples with redundancy: {has_jac_red:.1f}%")

    print(f"\nRSS Comparison:")
    print(f"  RSS (Semantic cluster-aware): {results_df['rss_semantic'].mean():.3f} ± {results_df['rss_semantic'].std():.3f}")
    print(f"  RSS (Jaccard cluster-aware):  {results_df['rss_jaccard'].mean():.3f} ± {results_df['rss_jaccard'].std():.3f}")
    print(f"  RSS (Vanilla LOO):            {results_df['rss_vanilla'].mean():.3f} ± {results_df['rss_vanilla'].std():.3f}")

    # Delta analysis
    results_df['delta_sem_van'] = results_df['rss_semantic'] - results_df['rss_vanilla']
    results_df['delta_jac_van'] = results_df['rss_jaccard'] - results_df['rss_vanilla']

    print(f"\nDelta Analysis:")
    print(f"  Semantic - Vanilla: {results_df['delta_sem_van'].mean():.3f} (avg diff)")
    print(f"  Jaccard - Vanilla:  {results_df['delta_jac_van'].mean():.3f} (avg diff)")

    # For samples WITH redundancy (semantic clusters)
    has_redundancy = results_df['max_semantic_cluster'] > 1
    if has_redundancy.sum() > 0:
        print(f"\nFor samples WITH semantic redundancy (n={has_redundancy.sum()}):")
        print(f"  RSS Semantic: {results_df.loc[has_redundancy, 'rss_semantic'].mean():.3f}")
        print(f"  RSS Vanilla:  {results_df.loc[has_redundancy, 'rss_vanilla'].mean():.3f}")
        print(f"  Delta: {results_df.loc[has_redundancy, 'delta_sem_van'].mean():.3f}")

    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()

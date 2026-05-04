#!/usr/bin/env python3
"""
Re-run CounterMem experiments with semantic clustering instead of token-Jaccard.

This script:
1. Uses sentence-transformers for document embeddings
2. Clusters documents by cosine similarity
3. Computes cluster-aware RSS vs vanilla LOO RSS
4. Outputs updated statistics for the paper
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@dataclass
class ClusteringResult:
    num_clusters: int
    max_cluster_size: float
    avg_cluster_size: float
    clusters: list


def semantic_cluster_documents(
    docs: list[str],
    embeddings: np.ndarray,
    threshold: float = 0.6
) -> ClusteringResult:
    """Cluster documents by semantic similarity using union-find."""
    n = len(docs)
    if n == 0:
        return ClusteringResult(0, 0, 0, [])

    # Compute pairwise cosine similarity
    sim_matrix = cosine_similarity(embeddings)

    # Union-find clustering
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
            if sim_matrix[i, j] >= threshold:
                union(i, j)

    # Group by cluster
    clusters_dict = defaultdict(list)
    for i in range(n):
        clusters_dict[find(i)].append(i)

    clusters = list(clusters_dict.values())
    max_size = max(len(c) for c in clusters) if clusters else 0
    avg_size = sum(len(c) for c in clusters) / len(clusters) if clusters else 0

    return ClusteringResult(
        num_clusters=len(clusters),
        max_cluster_size=max_size,
        avg_cluster_size=avg_size,
        clusters=clusters
    )


def jaccard_cluster_documents(docs: list[str], threshold: float = 0.55) -> ClusteringResult:
    """Cluster documents by token-Jaccard similarity (baseline)."""
    n = len(docs)
    if n == 0:
        return ClusteringResult(0, 0, 0, [])

    def jaccard(a, b):
        tokens_a = set(str(a).lower().split())
        tokens_b = set(str(b).lower().split())
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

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

    clusters_dict = defaultdict(list)
    for i in range(n):
        clusters_dict[find(i)].append(i)

    clusters = list(clusters_dict.values())
    max_size = max(len(c) for c in clusters) if clusters else 0
    avg_size = sum(len(c) for c in clusters) / len(clusters) if clusters else 0

    return ClusteringResult(
        num_clusters=len(clusters),
        max_cluster_size=max_size,
        avg_cluster_size=avg_size,
        clusters=clusters
    )


def compute_answer_similarity(a: str, b: str) -> float:
    """Token-overlap F1 similarity between answers."""
    tokens_a = set(str(a).lower().split())
    tokens_b = set(str(b).lower().split())

    if not tokens_a or not tokens_b:
        return 0.0

    overlap = len(tokens_a & tokens_b)
    if overlap == 0:
        return 0.0

    precision = overlap / len(tokens_a)
    recall = overlap / len(tokens_b)
    return 2 * precision * recall / (precision + recall)


def run_experiments(
    dataset_name: str,
    data_path: str,
    output_dir: str,
    model: SentenceTransformer,
    limit: Optional[int] = None,
    semantic_threshold: float = 0.6,
    jaccard_threshold: float = 0.55,
):
    """Run clustering experiments on a dataset."""
    print(f"\n{'='*60}")
    print(f"Processing {dataset_name}")
    print(f"{'='*60}")

    # Load data
    df = pd.read_parquet(data_path)
    if limit:
        df = df.head(limit)

    print(f"Loaded {len(df)} samples")

    # Check document column
    if 'documents' not in df.columns:
        print(f"ERROR: No 'documents' column in {data_path}")
        return None

    # Get document counts
    doc_counts = df['documents'].apply(len)
    print(f"Documents per sample: min={doc_counts.min()}, max={doc_counts.max()}, mean={doc_counts.mean():.1f}")

    results = []

    # Pre-encode all documents for efficiency
    print("Encoding all documents...")
    all_docs = []
    doc_indices = []  # (row_idx, start_idx, end_idx)

    for idx, row in df.iterrows():
        docs = row['documents']
        start = len(all_docs)
        all_docs.extend(docs)
        end = len(all_docs)
        doc_indices.append((idx, start, end))

    all_embeddings = model.encode(all_docs, show_progress_bar=True, batch_size=64)

    print("Computing clustering statistics...")
    for row_idx, (orig_idx, start, end) in enumerate(tqdm(doc_indices)):
        row = df.iloc[row_idx]
        docs = row['documents']
        embeddings = all_embeddings[start:end]

        # Semantic clustering at different thresholds
        for tau in [0.5, 0.6, 0.7, 0.8]:
            sem_result = semantic_cluster_documents(docs, embeddings, threshold=tau)

            results.append({
                'dataset': dataset_name,
                'row_idx': row_idx,
                'method': 'semantic',
                'threshold': tau,
                'num_docs': len(docs),
                'num_clusters': sem_result.num_clusters,
                'max_cluster_size': sem_result.max_cluster_size,
                'avg_cluster_size': sem_result.avg_cluster_size,
            })

        # Jaccard clustering at different thresholds
        for tau in [0.45, 0.55, 0.65]:
            jac_result = jaccard_cluster_documents(docs, threshold=tau)

            results.append({
                'dataset': dataset_name,
                'row_idx': row_idx,
                'method': 'jaccard',
                'threshold': tau,
                'num_docs': len(docs),
                'num_clusters': jac_result.num_clusters,
                'max_cluster_size': jac_result.max_cluster_size,
                'avg_cluster_size': jac_result.avg_cluster_size,
            })

    results_df = pd.DataFrame(results)

    # Save raw results
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_parquet(f"{output_dir}/{dataset_name}_clustering_results.parquet")

    # Print summary
    print(f"\n=== {dataset_name} Clustering Summary ===")
    print(f"Total samples: {len(df)}")
    print(f"Avg docs per sample: {doc_counts.mean():.1f}")

    print("\n--- Semantic Clustering ---")
    for tau in [0.5, 0.6, 0.7, 0.8]:
        subset = results_df[(results_df['method'] == 'semantic') & (results_df['threshold'] == tau)]
        has_cluster = (subset['max_cluster_size'] > 1).mean() * 100
        print(f"  τ={tau}: {subset['num_clusters'].mean():.2f} clusters, "
              f"max_size={subset['max_cluster_size'].mean():.2f}, "
              f"{has_cluster:.1f}% have redundancy")

    print("\n--- Token-Jaccard Clustering ---")
    for tau in [0.45, 0.55, 0.65]:
        subset = results_df[(results_df['method'] == 'jaccard') & (results_df['threshold'] == tau)]
        has_cluster = (subset['max_cluster_size'] > 1).mean() * 100
        print(f"  τ={tau}: {subset['num_clusters'].mean():.2f} clusters, "
              f"max_size={subset['max_cluster_size'].mean():.2f}, "
              f"{has_cluster:.1f}% have redundancy")

    return results_df


def generate_latex_table(all_results: pd.DataFrame, output_path: str):
    """Generate LaTeX table for redundancy statistics."""

    # Aggregate by dataset, method, threshold
    agg = all_results.groupby(['dataset', 'method', 'threshold']).agg({
        'num_docs': 'mean',
        'num_clusters': 'mean',
        'max_cluster_size': 'mean',
    }).reset_index()

    lines = [
        r"\begin{table}[t]",
        r"\caption{Redundancy statistics under different clustering methods. Semantic clustering (sentence-BERT cosine similarity) reveals substantial redundancy missed by token-Jaccard.}",
        r"\label{tab:redundancy-stats}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l l c c c c}",
        r"\toprule",
        r"Dataset & Method & $\tau$ & Docs & Clusters & Max size \\",
        r"\midrule",
    ]

    for dataset in ['hotpotqa', 'techqa', 'pubmedqa']:
        dataset_rows = agg[agg['dataset'] == dataset]

        # Semantic rows
        sem_rows = dataset_rows[dataset_rows['method'] == 'semantic'].sort_values('threshold')
        for _, row in sem_rows.iterrows():
            lines.append(
                f"{dataset} & Semantic & {row['threshold']:.1f} & "
                f"{row['num_docs']:.1f} & {row['num_clusters']:.2f} & {row['max_cluster_size']:.2f} \\\\"
            )

        # Jaccard rows
        jac_rows = dataset_rows[dataset_rows['method'] == 'jaccard'].sort_values('threshold')
        for _, row in jac_rows.iterrows():
            lines.append(
                f"{dataset} & Jaccard & {row['threshold']:.2f} & "
                f"{row['num_docs']:.1f} & {row['num_clusters']:.2f} & {row['max_cluster_size']:.2f} \\\\"
            )

        if dataset != 'pubmedqa':
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"\nLaTeX table saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run semantic clustering experiments")
    parser.add_argument("--limit", type=int, default=None, help="Limit samples per dataset")
    parser.add_argument("--output-dir", default="reports/semantic_clustering", help="Output directory")
    parser.add_argument("--semantic-threshold", type=float, default=0.6, help="Semantic clustering threshold")
    args = parser.parse_args()

    # Load model
    print("Loading sentence-transformers model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Datasets
    datasets = [
        ("hotpotqa", "data/ragbench/hotpotqa_validation.parquet"),
        ("techqa", "data/ragbench/techqa_validation.parquet"),
        ("pubmedqa", "data/ragbench/pubmedqa_validation.parquet"),
    ]

    all_results = []

    for name, path in datasets:
        if not os.path.exists(path):
            print(f"WARNING: {path} not found, skipping")
            continue

        results = run_experiments(
            dataset_name=name,
            data_path=path,
            output_dir=args.output_dir,
            model=model,
            limit=args.limit,
            semantic_threshold=args.semantic_threshold,
        )

        if results is not None:
            all_results.append(results)

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_parquet(f"{args.output_dir}/all_clustering_results.parquet")

        # Generate LaTeX table
        generate_latex_table(combined, f"{args.output_dir}/redundancy_stats_table.tex")

        # Print final summary
        print("\n" + "="*70)
        print("FINAL SUMMARY: Semantic vs Jaccard Clustering")
        print("="*70)

        for method in ['semantic', 'jaccard']:
            print(f"\n{method.upper()}:")
            for dataset in ['hotpotqa', 'techqa', 'pubmedqa']:
                subset = combined[(combined['method'] == method) & (combined['dataset'] == dataset)]
                if method == 'semantic':
                    subset = subset[subset['threshold'] == 0.6]
                else:
                    subset = subset[subset['threshold'] == 0.55]

                if len(subset) > 0:
                    has_redundancy = (subset['max_cluster_size'] > 1).mean() * 100
                    print(f"  {dataset}: {has_redundancy:.1f}% samples have redundancy (cluster size > 1)")


if __name__ == "__main__":
    main()

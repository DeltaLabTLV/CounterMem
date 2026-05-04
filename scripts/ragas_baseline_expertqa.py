#!/usr/bin/env python3
"""
RAGAS baseline evaluation on ExpertQA with human attribution labels.

This script computes RAGAS faithfulness and context precision scores
on ExpertQA data and compares them with human-annotated support ratios.

The goal is to establish RAGAS as a baseline for comparison with CounterMem metrics.

Usage:
  python3 scripts/ragas_baseline_expertqa.py \
    --data data/ExpertQA/expertqa_flat.parquet \
    --limit 100 \
    --out reports/ragas_expertqa_baseline.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from sklearn.metrics import roc_auc_score

# RAGAS imports
try:
    from ragas import evaluate
    from ragas.metrics import faithfulness, context_precision
    from ragas import RunConfig
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("Warning: RAGAS not fully available. Install with: pip install ragas datasets", file=sys.stderr)


def aggregate_support(claim_support: List[str]) -> float:
    """Aggregate human claim-level support labels into a single ratio."""
    supported = 0
    total = 0
    for s in claim_support:
        total += 1
        if s and s.lower().startswith(("complete", "partial")):
            supported += 1
    return supported / total if total else 0.0


def choose_evidences(claims: List[dict], max_evidence: int = 6) -> List[str]:
    """Extract evidence texts from claims structure."""
    evidences: List[str] = []
    for c in claims:
        for ev in c.get("evidence", []):
            if isinstance(ev, str) and ev.strip():
                evidences.append(ev.strip())
            if len(evidences) >= max_evidence:
                break
        if len(evidences) >= max_evidence:
            break
    return evidences


def prepare_ragas_dataset(df: pd.DataFrame, max_evidence: int = 6) -> Dataset:
    """Convert ExpertQA DataFrame to RAGAS-compatible Dataset."""
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for _, row in df.iterrows():
        claims = json.loads(row["claims"]) if isinstance(row["claims"], str) else row["claims"]
        evidences = choose_evidences(claims, max_evidence=max_evidence)

        question = row["question"]
        # Use the revised answer if available, otherwise the original
        answer = row.get("revised_answer_string") or row.get("answer_string") or ""

        questions.append(question)
        answers.append(answer)
        contexts.append(evidences)
        ground_truths.append(answer)  # For RAGAS we use the answer as ground truth

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })


def run_ragas_evaluation(dataset: Dataset, model_name: str = "gpt-4o-mini") -> dict:
    """Run RAGAS evaluation with faithfulness and context precision."""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=model_name, temperature=0)

    run_config = RunConfig(max_workers=4, timeout=120)

    result = evaluate(
        dataset,
        metrics=[faithfulness, context_precision],
        llm=llm,
        run_config=run_config,
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ExpertQA/expertqa_flat.parquet"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-evidence", type=int, default=6)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--out", type=Path, default=Path("reports/ragas_expertqa_baseline.parquet"))
    args = parser.parse_args()

    if not RAGAS_AVAILABLE:
        print("RAGAS not available. Please install: pip install ragas datasets langchain-openai", file=sys.stderr)
        sys.exit(1)

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading data from {args.data}...")
    df = pd.read_parquet(args.data)
    if args.offset:
        df = df.iloc[args.offset:]
    if args.limit:
        df = df.head(args.limit)

    print(f"Processing {len(df)} rows...")

    # Compute human support ratios
    support_ratios = []
    for _, row in df.iterrows():
        claim_support = json.loads(row["claim_support"]) if isinstance(row["claim_support"], str) else row["claim_support"]
        support_ratios.append(aggregate_support(claim_support))
    df = df.copy()
    df["human_support_ratio"] = support_ratios

    # Prepare RAGAS dataset
    print("Preparing RAGAS dataset...")
    ragas_dataset = prepare_ragas_dataset(df, max_evidence=args.max_evidence)

    # Run RAGAS evaluation
    print(f"Running RAGAS evaluation with {args.model}...")
    try:
        result = run_ragas_evaluation(ragas_dataset, model_name=args.model)
        result_df = result.to_pandas()

        # Merge with original data
        df = df.reset_index(drop=True)
        df["ragas_faithfulness"] = result_df["faithfulness"]
        df["ragas_context_precision"] = result_df["context_precision"]

    except Exception as e:
        print(f"RAGAS evaluation failed: {e}", file=sys.stderr)
        df["ragas_faithfulness"] = None
        df["ragas_context_precision"] = None

    # Save results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")

    # Analysis
    print("\n=== RAGAS BASELINE RESULTS ===")
    print(f"Samples: {len(df)}")

    if df["ragas_faithfulness"].notna().any():
        print(f"\nRAGAS Faithfulness (mean): {df['ragas_faithfulness'].mean():.3f}")
        print(f"RAGAS Context Precision (mean): {df['ragas_context_precision'].mean():.3f}")
        print(f"Human Support Ratio (mean): {df['human_support_ratio'].mean():.3f}")

        # Correlation with human labels
        valid = df[df["ragas_faithfulness"].notna()].copy()
        if len(valid) > 10:
            from scipy.stats import pearsonr, spearmanr

            # Pearson correlation
            r_faith, p_faith = pearsonr(valid["ragas_faithfulness"], valid["human_support_ratio"])
            r_ctx, p_ctx = pearsonr(valid["ragas_context_precision"], valid["human_support_ratio"])

            print(f"\nCorrelation with Human Labels:")
            print(f"  Faithfulness vs Human: r={r_faith:.3f} (p={p_faith:.4f})")
            print(f"  Context Precision vs Human: r={r_ctx:.3f} (p={p_ctx:.4f})")

            # Binary classification (support_ratio >= 0.5 as positive)
            valid["human_binary"] = (valid["human_support_ratio"] >= 0.5).astype(int)
            if valid["human_binary"].nunique() > 1:
                try:
                    auc_faith = roc_auc_score(valid["human_binary"], valid["ragas_faithfulness"])
                    auc_ctx = roc_auc_score(valid["human_binary"], valid["ragas_context_precision"])
                    print(f"\nROC-AUC for predicting well-supported answers:")
                    print(f"  RAGAS Faithfulness: {auc_faith:.3f}")
                    print(f"  RAGAS Context Precision: {auc_ctx:.3f}")
                except Exception as e:
                    print(f"Could not compute ROC-AUC: {e}")
    else:
        print("No valid RAGAS scores computed.")


if __name__ == "__main__":
    main()

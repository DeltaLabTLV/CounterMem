#!/usr/bin/env python3
"""Run RAGChecker metrics on the 3 broken baselines from exp_propagation_3x3.py output.

RAGChecker (Amazon Research, 2024) provides component-level diagnostic metrics:
  - Retriever: claim_recall, context_precision
  - Generator: context_utilization, noise_sensitivity, hallucination, self_knowledge, faithfulness
  - Overall: precision, recall, f1

Like RAGAS, RAGChecker does NOT decompose retrieval from rerank — both are folded into
the single "retriever" component. This is the central comparison for Section 5.7:
both RAGAS and RAGChecker are aggregate-component frameworks; CounterMem trace is
stage-localized and discriminates retrieval from rerank.

Uses Anthropic Claude Sonnet via LiteLLM as both extractor and checker.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
load_dotenv(REPO / ".env")

from ragchecker import RAGChecker, RAGResults  # noqa: E402
from ragchecker.metrics import all_metrics  # noqa: E402


def extract_context_blocks(prompt: str) -> List[str]:
    """Pull [Doc i]\\n...content blocks out of the formatted prompt string."""
    if not prompt:
        return []
    m = re.search(r"Context:\s*\n(.*?)(?:\n\nAnswer:|$)", prompt, flags=re.DOTALL)
    if not m:
        return []
    ctx = m.group(1)
    blocks = re.split(r"\n\n(?=\[Doc \d+\])", ctx)
    out = []
    for b in blocks:
        b = re.sub(r"^\[Doc \d+\]\s*\n", "", b).strip()
        if b and b != "(no context)":
            out.append(b)
    return out


def df_to_ragchecker_json(df: pd.DataFrame) -> dict:
    """Build RAGChecker-format JSON from our parquet."""
    results = []
    for i, row in df.iterrows():
        contexts = extract_context_blocks(row.get("prompt", "") or "")
        retrieved = [{"doc_id": f"doc_{j}", "text": c} for j, c in enumerate(contexts)]
        results.append({
            "query_id": str(row.get("query_idx", i)) + "_" + str(row.get("baseline", "")),
            "query": str(row.get("question", "") or ""),
            "gt_answer": str(row.get("ref_answer", "") or ""),
            "response": str(row.get("answer", "") or ""),
            "retrieved_context": retrieved,
        })
    return {"results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True,
                    help="propagation main parquet (output of exp_propagation_3x3.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="anthropic/claude-sonnet-4-6",
                    help="LiteLLM model name for extractor + checker")
    ap.add_argument("--batch-extractor", type=int, default=8)
    ap.add_argument("--batch-checker", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0,
                    help="If >0, run only first N baseline rows (for smoke test)")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df[df["repair"] == "none"].reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit).reset_index(drop=True)
    print(f"Loaded {len(df)} baseline rows ({df['baseline'].nunique()} baselines)", file=sys.stderr)

    payload = df_to_ragchecker_json(df)
    avg_retrieved = sum(len(r["retrieved_context"]) for r in payload["results"]) / max(len(payload["results"]), 1)
    print(f"Built RAGChecker payload: avg {avg_retrieved:.1f} retrieved chunks/row", file=sys.stderr)

    rag_results = RAGResults.from_json(json.dumps(payload))
    print(f"Running RAGChecker with model={args.model}...", file=sys.stderr)
    evaluator = RAGChecker(
        extractor_name=args.model,
        checker_name=args.model,
        batch_size_extractor=args.batch_extractor,
        batch_size_checker=args.batch_checker,
    )
    evaluator.evaluate(rag_results, all_metrics)

    # Convert per-query results back to a dataframe row-by-row.
    metric_keys = ["precision", "recall", "f1",
                   "claim_recall", "context_precision",
                   "context_utilization", "noise_sensitivity_in_relevant",
                   "noise_sensitivity_in_irrelevant", "hallucination",
                   "self_knowledge", "faithfulness"]
    rows_out = []
    for i, r in enumerate(rag_results.results):
        m = getattr(r, "metrics", {}) or {}
        if isinstance(m, dict):
            metric_dict = m
        else:
            # Try dataclass-like access
            metric_dict = {k: getattr(m, k, None) for k in metric_keys}
        out_row = df.iloc[i].to_dict()
        for k in metric_keys:
            v = metric_dict.get(k) if isinstance(metric_dict, dict) else None
            out_row[f"ragchecker_{k}"] = v
        rows_out.append(out_row)

    out_df = pd.DataFrame(rows_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Saved {len(out_df)} rows with RAGChecker metrics to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

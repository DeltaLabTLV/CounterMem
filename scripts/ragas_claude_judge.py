#!/usr/bin/env python3
"""
RAGAS evaluation on ExpertQA with Claude-Sonnet as judge LLM (multi-judge robustness).

Mirrors `ragas_baseline_expertqa.py` but uses langchain_anthropic.ChatAnthropic
instead of langchain_openai.ChatOpenAI as the RAGAS evaluator. Output schema is
identical to `ragas_expertqa_200.parquet` so downstream analyses can swap.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
load_dotenv(REPO / ".env")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# RAGAS imports
from ragas import evaluate  # noqa: E402
from ragas.metrics import faithfulness, context_precision  # noqa: E402
from ragas import RunConfig  # noqa: E402
from datasets import Dataset  # noqa: E402
from tools.anthropic_cached_chat import CachedChatAnthropic  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402


def aggregate_support(claim_support: List[str]) -> float:
    supported = total = 0
    for s in claim_support:
        total += 1
        if s and s.lower().startswith(("complete", "partial")):
            supported += 1
    return supported / total if total else 0.0


def choose_evidences(claims: List[dict], max_evidence: int = 6) -> List[str]:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "data" / "ExpertQA" / "expertqa_flat.parquet")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-evidence", type=int, default=6)
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet")
    args = ap.parse_args()

    df = pd.read_parquet(args.data).head(args.limit)
    support_ratios = []
    for _, row in df.iterrows():
        cs = json.loads(row["claim_support"]) if isinstance(row["claim_support"], str) else row["claim_support"]
        support_ratios.append(aggregate_support(cs))
    df = df.copy()
    df["human_support_ratio"] = support_ratios

    questions, answers, contexts, ground_truths = [], [], [], []
    for _, row in df.iterrows():
        claims = json.loads(row["claims"]) if isinstance(row["claims"], str) else row["claims"]
        evidences = choose_evidences(claims, max_evidence=args.max_evidence)
        ans = row.get("revised_answer_string") or row.get("answer_string") or ""
        questions.append(row["question"])
        answers.append(ans)
        contexts.append(evidences)
        ground_truths.append(ans)
    ragas_dataset = Dataset.from_dict({
        "question": questions, "answer": answers,
        "contexts": contexts, "ground_truth": ground_truths,
    })

    print(f"Running RAGAS with judge {args.model} on {len(df)} rows...", file=sys.stderr)
    llm = LangchainLLMWrapper(CachedChatAnthropic(
        model=args.model, temperature=0, max_tokens=2048,
    ))
    run_config = RunConfig(max_workers=4, timeout=180)
    result = evaluate(
        ragas_dataset, metrics=[faithfulness, context_precision],
        llm=llm, run_config=run_config,
    )
    rdf = result.to_pandas()
    df = df.reset_index(drop=True)
    df["ragas_faithfulness"] = rdf["faithfulness"]
    df["ragas_context_precision"] = rdf["context_precision"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved to {args.out}", file=sys.stderr)
    print(f"\nMeans (judge={args.model}):")
    print(f"  faithfulness: {df['ragas_faithfulness'].mean():.3f}")
    print(f"  context_precision: {df['ragas_context_precision'].mean():.3f}")


if __name__ == "__main__":
    main()

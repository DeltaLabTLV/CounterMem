#!/usr/bin/env python3
"""Run RAGAS metrics on the 3 broken baselines from exp_propagation_3x3.py output.

Reads the main parquet (filters to rows with repair=='none'); for each (baseline, query)
computes faithfulness, context_precision, context_recall, answer_relevancy.

Uses CachedChatAnthropic so the RAGAS rubric prefix is cached in Anthropic prompt cache
(~40% input cost reduction on long RAGAS prompts).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy, context_precision, context_recall, faithfulness,
)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
load_dotenv(REPO / ".env")

from tools.anthropic_cached_chat import CachedChatAnthropic  # noqa: E402


def extract_context_blocks(prompt: str) -> List[str]:
    """Pull [Doc i]\\n...content blocks out of the formatted prompt string.

    Driver's prompt format is:
        ... Question: <q>\\n\\nContext:\\n[Doc 1]\\n<text>\\n\\n[Doc 2]\\n<text>\\n\\nAnswer:
    """
    if not prompt:
        return []
    # Find Context: block
    m = re.search(r"Context:\s*\n(.*?)(?:\n\nAnswer:|$)", prompt, flags=re.DOTALL)
    if not m:
        return []
    ctx = m.group(1)
    # Each doc is "[Doc N]\n<text>" separated by \n\n
    blocks = re.split(r"\n\n(?=\[Doc \d+\])", ctx)
    out = []
    for b in blocks:
        b = re.sub(r"^\[Doc \d+\]\s*\n", "", b).strip()
        if b and b != "(no context)":
            out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True,
                    help="propagation main parquet (output of exp_propagation_3x3.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df[df["repair"] == "none"].reset_index(drop=True)
    print(f"Loaded {len(df)} baseline rows ({df['baseline'].nunique()} baselines)", file=sys.stderr)

    # Extract contexts from the prompt strings
    contexts = df["prompt"].fillna("").map(extract_context_blocks).tolist()
    avg_blocks = sum(len(c) for c in contexts) / max(len(contexts), 1)
    print(f"Extracted contexts: avg {avg_blocks:.1f} blocks/row", file=sys.stderr)

    # ground_truth = ref_answer (from HotpotQA gold response)
    ground_truth = df["ref_answer"].fillna("").tolist()

    ds = Dataset.from_dict({
        "question": df["question"].tolist(),
        "answer": df["answer"].fillna("").tolist(),
        "contexts": contexts,
        "ground_truth": ground_truth,
    })

    print(f"Running RAGAS with judge {args.model} on {len(ds)} rows...", file=sys.stderr)
    llm = LangchainLLMWrapper(CachedChatAnthropic(
        model=args.model, temperature=0, max_tokens=2048,
    ))
    # Use local MiniLM embeddings instead of default OpenAI (avoids OPENAI_API_KEY requirement).
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    )
    run_config = RunConfig(max_workers=args.max_workers, timeout=180)
    result = evaluate(
        ds, metrics=[faithfulness, context_precision, context_recall, answer_relevancy],
        llm=llm, embeddings=embeddings, run_config=run_config,
    )
    rdf = result.to_pandas()

    df = df.reset_index(drop=True)
    for col in ["faithfulness", "context_precision", "context_recall", "answer_relevancy"]:
        if col in rdf.columns:
            df[f"ragas_{col}"] = rdf[col]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

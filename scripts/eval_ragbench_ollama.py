#!/usr/bin/env python3
"""
Run a lightweight Ollama/Qwen chat evaluation over ragbench parquet files.

Usage:
  python3 scripts/eval_ragbench_ollama.py \
    --data data/ragbench/ragbench_all.parquet \
    --config tatqa --split test --limit 20 \
    --out reports/qwen3_tatqa_test.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd
import requests


def build_prompt(question: str, documents: List[str]) -> str:
    # Concatenate context blocks; keep it simple and positional.
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks)
    return (
        "You are a concise RAG QA model. Answer ONLY using the provided context. "
        "If the context is insufficient or conflicting, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def chat_completion(base_url: str, model: str, prompt: str, timeout: int = 60) -> str:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    resp = requests.post(
        url,
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return content.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Parquet file to read.")
    parser.add_argument("--config", type=str, default=None, help="Filter by ragbench config.")
    parser.add_argument("--split", type=str, default=None, help="Filter by split.")
    parser.add_argument("--limit", type=int, default=50, help="Max number of rows to evaluate.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/ollama_eval.parquet"),
        help="Where to save the enriched parquet.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL (will append /v1/chat/completions).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("RAGOPS_LLM_MODEL", "qwen3:8b"),
        help="Ollama model name to use.",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if args.config:
        df = df[df["config"] == args.config]
    if args.split:
        df = df[df["split"] == args.split]
    if args.limit:
        df = df.head(args.limit)

    if df.empty:
        print("No rows match the specified filters.", file=sys.stderr)
        sys.exit(1)

    outputs = []
    for idx, row in df.iterrows():
        prompt = build_prompt(row["question"], row["documents"])
        try:
            answer = chat_completion(args.base_url, args.model, prompt)
        except Exception as exc:
            answer = f"[error] {exc}"
        outputs.append(answer)
        if len(outputs) % 10 == 0:
            print(f"Processed {len(outputs)} rows...", file=sys.stderr)

    df = df.copy()
    df["ollama_model"] = args.model
    df["ollama_answer"] = outputs

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()

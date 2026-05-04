#!/usr/bin/env python3
"""
Lightweight retrieval-config ablation by varying k on RAGBench.

Goal: show that CounterMem signals vary across retrieval configurations (k),
even when the benchmark provides a fixed candidate set.

We only compute:
  - base_quality (vs reference)
  - PLS (similarity vs null-context answer)
This keeps runtime manageable.

Example:
  python3 scripts/k_sweep_ragbench.py --dataset hotpotqa --limit 80 --ks 1 2 4 \\
    --out reports/k_sweep_hotpotqa.parquet
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm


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


def rerank_docs_simple(question: str, docs: Sequence[str]) -> List[str]:
    q = set(_tokenize(question))
    scored = []
    for d in docs:
        dt = set(_tokenize(d))
        score = len(q & dt) / (len(q) + 1e-9)
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored]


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


def ollama_chat(prompt: str, model: str, max_tokens: int, timeout: int) -> str:
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": int(max_tokens),
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return (resp.json()["choices"][0]["message"]["content"] or "").strip()


def safe_ollama(prompt: str, model: str, max_tokens: int, timeout: int) -> str:
    # Retry once with a larger token budget if the model returns empty text.
    for t in [max_tokens, max(512, max_tokens * 2)]:
        try:
            text = ollama_chat(prompt, model=model, max_tokens=t, timeout=timeout)
        except Exception:
            text = ""
        if text.strip():
            return text
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotpotqa", "techqa", "pubmedqa"], default="hotpotqa")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", type=Path, default=Path("reports/k_sweep.parquet"))
    args = ap.parse_args()

    df = pd.read_parquet(f"data/ragbench/{args.dataset}_validation.parquet")
    if args.offset:
        df = df.iloc[args.offset:]
    if args.limit:
        df = df.head(args.limit)

    results = []
    for row_idx, row in tqdm(df.iterrows(), total=len(df), desc="k-sweep"):
        q = str(row["question"])
        docs = list(row["documents"])
        if args.rerank:
            docs = rerank_docs_simple(q, docs)
        ref = str(row.get("response") or "")

        null_answer = safe_ollama(build_prompt(q, []), model=args.model, max_tokens=args.max_tokens, timeout=args.timeout)

        for k in args.ks:
            d = docs[: int(k)]
            base_answer = safe_ollama(build_prompt(q, d), model=args.model, max_tokens=args.max_tokens, timeout=args.timeout)
            results.append(
                {
                    "dataset": args.dataset,
                    "row_idx": int(row_idx),
                    "k": int(k),
                    "rerank": bool(args.rerank),
                    "base_quality": overlap_f1(base_answer, ref),
                    "pls": overlap_f1(base_answer, null_answer),
                    "base_answer_empty": int(not base_answer.strip()),
                    "null_answer_empty": int(not null_answer.strip()),
                }
            )

    out = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    # quick summary
    g = out.groupby(["k", "rerank"]).agg(
        n=("base_quality", "size"),
        base_quality=("base_quality", "mean"),
        pls=("pls", "mean"),
        empty_base=("base_answer_empty", "mean"),
        empty_null=("null_answer_empty", "mean"),
    )
    print(g.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Saved {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()

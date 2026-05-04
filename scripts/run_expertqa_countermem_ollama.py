#!/usr/bin/env python3
"""
CounterMem evaluation on ExpertQA using Ollama (OpenAI-style endpoint).

Each answer in ExpertQA already has human claim-level support labels.
We aggregate them into a support ratio and compare with CounterMem signals:
  - base_quality: lexical F1 vs revised_answer_string (if available) else answer_string
  - pls: similarity(base_answer, null_answer)
  - avg_rss: stability when removing one evidence snippet at a time
  - nr: stability when injecting a foreign evidence snippet
  - attrib_reliability: (1 - pls + avg_rss + nr) / 3

Usage:
  python3 scripts/run_expertqa_countermem_ollama.py \
    --data data/ExpertQA/expertqa_flat.parquet \
    --model qwen3:8b \
    --base-url http://localhost:11434 \
    --limit 10 \
    --out reports/expertqa_countermem.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import List, Sequence

import pandas as pd
import requests
from dotenv import load_dotenv

# Load environment variables from .env
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    print(f"Loaded .env from {env_path}", file=sys.stderr)
else:
    load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.countermem.metrics import semantic_similarity, cluster_documents_semantic

OPENAI_KEY = os.getenv("OPENAI_API_KEY")


def build_prompt(question: str, evidences: List[str]) -> str:
    blocks = []
    for idx, ev in enumerate(evidences):
        blocks.append(f"[Evidence {idx+1}]\n{ev}")
    context = "\n\n".join(blocks) if blocks else "(no evidence provided)"
    return (
        "Answer ONLY using the evidence. If evidence is missing or conflicting, say you don't know.\n\n"
        f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:"
    )


def chat_completion(base_url: str, model: str, prompt: str, timeout: int = 120, api_key: str = None) -> str:
    """Support Ollama, OpenAI, and Claude API."""
    is_claude = "api.anthropic.com" in base_url or model.startswith("claude")
    
    if is_claude:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key or os.getenv("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        payload = {
            "model": model if model.startswith("claude") else "claude-3-haiku-20240307",
            "max_tokens": 512,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "system": "You are a careful, grounded assistant. Answer ONLY using the provided evidence."
        }
    else:
        url = base_url.rstrip("/") + "/v1/chat/completions"
        headers = {}
        if "api.openai.com" in base_url and OPENAI_KEY:
            headers["Authorization"] = f"Bearer {OPENAI_KEY}"
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "messages": [
                {"role": "system", "content": "You are a careful, grounded assistant."},
                {"role": "user", "content": prompt},
            ],
        }
    
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    
    if is_claude:
        return data["content"][0]["text"].strip()
    else:
        return data["choices"][0]["message"]["content"].strip()


def safe_chat_completion(base_url: str, model: str, prompt: str, timeout: int, api_key: str = None) -> tuple[str, str]:
    try:
        return chat_completion(base_url, model, prompt, timeout=timeout, api_key=api_key), ""
    except Exception as exc:
        return "", str(exc)


def aggregate_support(claim_support: List[str]) -> float:
    supported = 0
    total = 0
    for s in claim_support:
        total += 1
        if s and s.lower().startswith(("complete", "partial")):
            supported += 1
    return supported / total if total else 0.0


def choose_evidences(claims: List[dict], max_evidence: int = 4) -> List[str]:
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


def evaluate_row(row, base_url: str, model: str, max_evidence: int, api_key: str = None) -> dict:
    claims = json.loads(row["claims"])
    claim_support = json.loads(row["claim_support"])
    evidences = choose_evidences(claims, max_evidence=max_evidence)
    question = row["question"]

    base_prompt = build_prompt(question, evidences)
    base_answer, err = safe_chat_completion(base_url, model, base_prompt, timeout=120, api_key=api_key)
    ref_answer = row["revised_answer_string"] or row["answer_string"]
    base_quality = semantic_similarity(base_answer, ref_answer or "")

    null_prompt = build_prompt(question, [])
    null_answer, err2 = safe_chat_completion(base_url, model, null_prompt, timeout=120, api_key=api_key)
    pls = semantic_similarity(base_answer, null_answer)

    rss_scores: List[float] = []
    clusters = cluster_documents_semantic(evidences, threshold=0.75)
    for cluster in clusters:
        deltas = []
        for ev in cluster:
            reduced = [e for e in evidences if e != ev]
            prompt = build_prompt(question, reduced)
            pert, _ = safe_chat_completion(base_url, model, prompt, timeout=120, api_key=api_key)
            delta = 1 - semantic_similarity(base_answer, pert)
            deltas.append(delta)
        rss = 1 - sum(deltas) / len(deltas)
        rss_scores.append(max(0.0, min(1.0, rss)))
    avg_rss = sum(rss_scores) / len(rss_scores) if rss_scores else 0.0

    noise_doc = evidences[1] if len(evidences) > 1 else ""
    noisy_prompt = build_prompt(question, evidences + ([noise_doc + " (noisy)"] if noise_doc else []))
    noisy_answer, err3 = safe_chat_completion(base_url, model, noisy_prompt, timeout=120, api_key=api_key)
    nr = semantic_similarity(base_answer, noisy_answer)

    attrib_reliability = (1 - pls + avg_rss + nr) / 3

    support_ratio = aggregate_support(claim_support)

    return {
        "eval_model": model,
        "eval_base_url": base_url,
        "eval_max_evidence": max_evidence,
        "base_answer": base_answer,
        "base_quality": base_quality,
        "null_answer": null_answer,
        "pls": pls,
        "avg_rss": avg_rss,
        "nr": nr,
        "attrib_reliability": attrib_reliability,
        "support_ratio": support_ratio,
        "error": " | ".join([e for e in [err, err2, err3] if e])[:2000],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ExpertQA/expertqa_flat.parquet"))
    parser.add_argument("--model", type=str, default=os.getenv("RAGOPS_LLM_MODEL", "qwen3:8b"))
    parser.add_argument("--base-url", type=str, default=os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-evidence", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--api-key", type=str, default=os.getenv("ANTHROPIC_API_KEY"))
    parser.add_argument("--out", type=Path, default=Path("reports/expertqa_countermem.parquet"))
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if args.offset:
        df = df.iloc[args.offset :]
    if args.limit:
        df = df.head(args.limit)
    def _work(item):
        idx, row = item
        try:
            metrics = evaluate_row(row, args.base_url, args.model, args.max_evidence, api_key=args.api_key)
        except Exception as exc:
            metrics = {
                "base_answer": "",
                "base_quality": 0.0,
                "null_answer": "",
                "pls": 1.0,
                "avg_rss": 0.0,
                "nr": 0.0,
                "attrib_reliability": 0.0,
                "support_ratio": 0.0,
                "error": str(exc),
            }
        merged = row.to_dict()
        merged.update(metrics)
        return merged

    results = []
    if args.workers <= 1:
        for idx, (_, row) in enumerate(df.iterrows()):
            results.append(_work((idx, row)))
            if (idx + 1) % 5 == 0:
                print(f"Processed {idx+1} rows...", file=sys.stderr)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        items = [(i, row) for i, (_, row) in enumerate(df.iterrows())]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_work, item) for item in items]
            done = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done += 1
                if done % 25 == 0:
                    print(f"Completed {done} rows...", file=sys.stderr)

    out_df = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Saved {len(out_df)} rows to {args.out}")
    agg = out_df[["base_quality", "pls", "avg_rss", "nr", "attrib_reliability", "support_ratio"]].mean()
    print("Mean metrics:")
    for k, v in agg.items():
        print(f"  {k:18s}: {v:.3f}")


if __name__ == "__main__":
    main()

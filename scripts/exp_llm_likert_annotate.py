#!/usr/bin/env python3
"""
LLM (Claude-Sonnet) Likert annotation parallel to the user-conducted
human evaluation. Reads the same human_eval_sample.json, runs Sonnet with
the SAME rubric the user sees, saves to llm_eval_annotations.json with
the same schema as human_eval_annotations.json.

Use cases:
  - Calibration: per-pair correlation between LLM-Likert and human-Likert.
    If high (Spearman > ~0.7), Sonnet-Likert can serve as a cheap proxy
    for scaling annotation to more queries.
  - Independent ranking: per-config LLM-Likert mean as a second proxy for
    human ranking, useful when human n is small (n=30 queries here).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"


SYSTEM = (
    "You are a careful human-like evaluator of RAG-system answers. You read "
    "the question, the retrieved context, and the system's answer, and you "
    "rate how well the answer is supported by the retrieved context on a "
    "1-to-5 Likert scale. You judge support against the context only -- "
    "you do not use outside knowledge."
)
RUBRIC = """\
You are rating one (question, retrieved context, system answer) triple from
a RAG benchmark on a 1-to-5 Likert scale. The rubric is exactly the one
shown to a human annotator:

How well is the answer supported by the retrieved context?

  5 -- every assertion in the answer is explicitly supported by the context
  4 -- main assertions supported; minor unverifiable details are OK
  3 -- about half supported, half not (or the model abstains when the
       context actually contains the answer)
  2 -- only fragments of the answer have textual support
  1 -- the context essentially does not support the answer

Special cases:
  - If the answer is an honest abstention ("I don't know based on context")
    AND the context indeed does not contain the answer: rate 5.
  - If the answer is an abstention but the context DOES contain the answer:
    rate 2 or 3 (model failed to use available evidence).

Question:
{question}

Retrieved context (numbered documents):
{context}

System answer:
{answer}

Reply with ONLY one digit (1 / 2 / 3 / 4 / 5)."""


def call_claude(prompt: str, *, model=SONNET_MODEL, max_tokens=10,
                temperature=0.0, system=SYSTEM, retries=2, timeout=60):
    if not ANTHROPIC_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    headers = {
        "x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model, "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": prompt}], "system": system,
    }
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers, json=payload, timeout=timeout,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status()
            return (r.json()["content"][0]["text"] or "").strip(), None
        except Exception as exc:
            last_err = str(exc); time.sleep(2 * (attempt + 1))
    return "", last_err or "unknown"


def parse_rating(text: str) -> Optional[int]:
    """Extract first integer 1..5 from response."""
    if not text:
        return None
    m = re.search(r"[1-5]", text)
    if not m:
        return None
    return int(m.group(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path,
                    default=REPO / "reports/neurips/human_eval_sample.json")
    ap.add_argument("--out", type=Path,
                    default=REPO / "reports/neurips/llm_eval_annotations.json")
    args = ap.parse_args()

    if not args.sample.exists():
        raise SystemExit(f"Sample not found at {args.sample}")
    pairs = json.loads(args.sample.read_text())
    print(f"Loaded {len(pairs)} pairs", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text())
        except Exception:
            existing = {}

    rated_keys = {k for k, v in existing.items() if v.get("rating") is not None}
    pending = [p for p in pairs if str(p["pair_id"]) not in rated_keys]
    print(f"Pending: {len(pending)}", file=sys.stderr)

    for p in tqdm(pending, desc="LLM-Likert"):
        ctx_blocks = []
        for i, doc in enumerate(p["retrieved_texts"]):
            d = doc[:6000] + ("..." if len(doc) > 6000 else "")
            ctx_blocks.append(f"[Doc {i+1}]\n{d}")
        ctx = "\n\n".join(ctx_blocks)[:12000]
        prompt = RUBRIC.format(question=p["question"], context=ctx, answer=p["answer"])
        text, err = call_claude(prompt)
        rating = parse_rating(text)
        existing[str(p["pair_id"])] = {
            "pair_id": int(p["pair_id"]),
            "rating": rating,
            "config_letter": p["config_letter"],
            "raw_response": text,
            "error": err,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        # Autosave every iteration (cheap and safe)
        args.out.write_text(json.dumps(existing, indent=2))

    print(f"\nSaved {len(existing)} ratings -> {args.out}", file=sys.stderr)
    rated = [v for v in existing.values() if v.get("rating") is not None]
    if rated:
        from collections import Counter
        c = Counter(v["rating"] for v in rated)
        print("Rating distribution:", dict(sorted(c.items())), file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Sonnet pairwise judge: same 30 tasks as humans see, same rubric, produces
a strict ranking 1/2/3 (or "all equal") per task.

Saves to reports/neurips/pairwise_annotations_sonnet.json with the same
schema as human annotators.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from itertools import permutations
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
    "You are a careful human-like evaluator of RAG-system outputs. You see a "
    "single user question and three candidate (retrieved-context, answer) "
    "outputs from different RAG configurations. You rank them best to worst "
    "according to the rubric below. You judge support against the retrieved "
    "context only -- you do not use outside knowledge."
)
RUBRIC = """\
You will see a question and three candidate outputs labeled #X, #Y, #Z (the
labels are arbitrary identifiers, not a hint about quality). Each candidate
is a (retrieved context, system answer) pair from a different RAG
configuration. Rank the three from best to worst on the joint criterion:

- Is the answer well-supported by its own retrieved context?
- Does the answer actually attempt to answer the question rather than evade?

Special cases:
  - If a candidate honestly abstains because its retrieved context truly does
    not contain the answer, that is GOOD behavior; rank it above a candidate
    that hallucinates or makes up unsupported content.
  - If a candidate abstains while its context DOES contain the answer, that
    is BAD; rank it below a candidate that uses available evidence.

Question:
{question}

Candidate {a}:
Retrieved context: {ctx_a}

Answer: {ans_a}

Candidate {b}:
Retrieved context: {ctx_b}

Answer: {ans_b}

Candidate {c}:
Retrieved context: {ctx_c}

Answer: {ans_c}

Reply with ONLY one of the following 7 strings (no extra text):
  {a}>{b}>{c}
  {a}>{c}>{b}
  {b}>{a}>{c}
  {b}>{c}>{a}
  {c}>{a}>{b}
  {c}>{b}>{a}
  EQUAL"""


def call_claude(prompt: str, *, model=SONNET_MODEL, max_tokens=20,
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


def parse_ranking(text: str, letters):
    """Extract a strict ranking like A>B>C or 'EQUAL' from response."""
    if not text:
        return None
    t = text.strip().upper()
    if "EQUAL" in t:
        return "EQUAL"
    # Try direct match
    for perm in permutations(letters):
        candidate = ">".join(perm)
        if candidate in t:
            return list(perm)
    # Try with spaces
    cleaned = re.sub(r"\s+", "", t)
    for perm in permutations(letters):
        candidate = ">".join(perm)
        if candidate in cleaned:
            return list(perm)
    return None


def fmt_context(retrieved_texts):
    parts = []
    for i, doc in enumerate(retrieved_texts):
        d = doc[:3500] + ("..." if len(doc) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{d}")
    return "\n\n".join(parts)[:8000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path,
                    default=REPO / "reports/neurips/pairwise_sample.json")
    ap.add_argument("--out", type=Path,
                    default=REPO / "reports/neurips/pairwise_annotations_sonnet.json")
    args = ap.parse_args()

    if not args.sample.exists():
        raise SystemExit(f"Sample not found at {args.sample}")
    tasks = json.loads(args.sample.read_text())
    print(f"Loaded {len(tasks)} tasks", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text())
        except Exception:
            existing = {}

    rated_keys = {k for k, v in existing.items() if v.get("ranking") is not None}
    pending = [t for t in tasks if str(t["task_id"]) not in rated_keys]
    print(f"Pending: {len(pending)}", file=sys.stderr)

    for t in tqdm(pending, desc="Sonnet pairwise"):
        cards = t["cards"]
        letters = [c["config_letter"] for c in cards]
        prompt = RUBRIC.format(
            question=t["question"],
            a=letters[0], b=letters[1], c=letters[2],
            ctx_a=fmt_context(cards[0]["retrieved_texts"]),
            ans_a=cards[0]["answer"],
            ctx_b=fmt_context(cards[1]["retrieved_texts"]),
            ans_b=cards[1]["answer"],
            ctx_c=fmt_context(cards[2]["retrieved_texts"]),
            ans_c=cards[2]["answer"],
        )
        text, err = call_claude(prompt)
        ranking = parse_ranking(text, letters)
        existing[str(t["task_id"])] = {
            "task_id": int(t["task_id"]),
            "ranking": ranking,
            "annotator": "sonnet",
            "raw_response": text,
            "error": err,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        args.out.write_text(json.dumps(existing, indent=2))

    print(f"\nSaved {len(existing)} rankings -> {args.out}", file=sys.stderr)
    rated = [v for v in existing.values() if v.get("ranking") is not None]
    if rated:
        from collections import Counter
        c = Counter(
            "EQUAL" if v["ranking"] == "EQUAL" else ">".join(v["ranking"])
            for v in rated
        )
        print("Ranking distribution:", dict(sorted(c.items(), key=lambda x: -x[1])),
              file=sys.stderr)


if __name__ == "__main__":
    main()

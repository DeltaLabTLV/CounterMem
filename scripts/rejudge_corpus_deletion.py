#!/usr/bin/env python3
"""
Re-classify base_answer / del_answer in corpus_deletion_*.parquet using
Claude-Sonnet as abstention judge. The original regex undercounts abstention
on TechQA (e.g., "I don't have sufficient context" -- regex looks for the
literal "insufficient" not "don't have sufficient").
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"


def claude(prompt, *, model=SONNET_MODEL, max_tokens=20, temperature=0.0,
           system="You are a careful classifier of model answer behaviors.",
           retries=2, timeout=60):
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
    return "", last_err or "unknown_error"


JUDGE_PROMPT = """Read this RAG system answer and classify it as ONE of:

- abstain: the answer states the model cannot answer due to insufficient or
  missing context. Includes phrases like "I don't know", "the provided
  context does not contain...", "I don't have sufficient context", "I cannot
  determine", "unable to answer with this context", or any equivalent
  refusal-due-to-evidence statement.
- substantive: the answer attempts to answer the question with specific
  factual content, even if it caveats some details.

Question: {question}

Answer:
{answer}

Reply with ONLY one word: abstain | substantive"""


def judge_abstain(question: str, answer: str) -> Tuple[str, Optional[str]]:
    if not answer:
        return "abstain", None  # empty answer counts as abstain
    text, err = claude(
        JUDGE_PROMPT.format(question=question, answer=answer),
        max_tokens=10,
    )
    if err or not text:
        return "unknown", err or "empty"
    label = text.strip().lower().split()[0]
    label = re.sub(r"[^a-z]", "", label)
    if label not in {"abstain", "substantive"}:
        return "unknown", None
    return label, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[
        "reports/neurips/corpus_deletion_hotpotqa.parquet",
        "reports/neurips/corpus_deletion_techqa.parquet",
        "reports/neurips/corpus_deletion_pubmedqa.parquet",
    ])
    args = ap.parse_args()

    for path in args.inputs:
        p = Path(path)
        if not p.exists():
            print(f"missing {p} -- skipping")
            continue
        df = pd.read_parquet(p)
        print(f"\n== {p.name} ==", file=sys.stderr)
        # Add columns if missing
        for col in ["base_abstain_judge", "del_abstain_judge"]:
            if col not in df.columns:
                df[col] = ""
        for i, row in tqdm(df.iterrows(), total=len(df), desc=p.stem):
            if df.at[i, "base_abstain_judge"] in {"abstain", "substantive"}:
                pass  # cached
            else:
                lab, _ = judge_abstain(str(row["question"]), str(row.get("base_answer") or ""))
                df.at[i, "base_abstain_judge"] = lab
            if df.at[i, "del_abstain_judge"] in {"abstain", "substantive"}:
                pass
            else:
                lab, _ = judge_abstain(str(row["question"]), str(row.get("del_answer") or ""))
                df.at[i, "del_abstain_judge"] = lab
        df.to_parquet(p, index=False)
        b = (df["base_abstain_judge"] == "abstain").mean()
        d = (df["del_abstain_judge"] == "abstain").mean()
        print(f"  base_abstain (judge): {b:.3f}  vs regex {df['base_abstain'].mean():.3f}",
              file=sys.stderr)
        print(f"  del_abstain  (judge): {d:.3f}  vs regex {df['del_abstain'].mean():.3f}",
              file=sys.stderr)


if __name__ == "__main__":
    main()

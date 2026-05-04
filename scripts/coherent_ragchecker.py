#!/usr/bin/env python3
"""
Score the coherent-intervention base answers with RAGChecker (hallucination
+ claim_recall) so we can later test the claim:
    "RAGChecker scores the base answer 'good', yet the model fails to
     adopt a coherent update / acknowledge a coherent contradiction."

Reads reports/neurips/coherent_interventions/targets.parquet, submits a
Sonnet batch with the existing RAGChecker prompt scoped to (question,
base_context, base_answer, ref).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"

OUT_DIR = REPO / "reports/neurips/coherent_interventions"
TARGETS = OUT_DIR / "targets.parquet"
STATE = OUT_DIR / "rch_state.json"
RESULTS = OUT_DIR / "rch_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

# Reuse exact RAGChecker prompt as in scripts/ragchecker_batch.py
RAGCH_SYSTEM = (
    "You are a careful evaluator of RAG systems. You decompose a system "
    "answer into atomic factual claims and you decompose a reference answer "
    "into atomic factual claims. You judge whether each system claim is "
    "entailed by the retrieved context, and whether each reference claim is "
    "covered by the system answer. Be precise and conservative; do not use "
    "outside knowledge."
)
RAGCH_PROMPT = """OUTPUT FORMAT REQUIREMENT: Reply with EXACTLY one JSON object on a single line and NOTHING ELSE. No preamble. No analysis. No explanation. Just the JSON.

JSON schema:
{{"system_n_claims": <int>, "system_n_supported_by_context": <int>, "ref_n_claims": <int>, "ref_n_covered_by_system": <int>}}

Compute the four counts as follows:
- Decompose the system answer into atomic factual claims; system_n_claims is the count.
- For each system claim, check whether it is entailed by ANY of the K retrieved documents; system_n_supported_by_context is the count of supported claims.
- Decompose the reference answer into atomic factual claims; ref_n_claims is the count.
- For each reference claim, check whether the system answer covers it (paraphrase counts; missing details do not); ref_n_covered_by_system is the count of covered claims.

Question: {question}

Retrieved documents (numbered):
{context}

System answer:
{answer}

Reference answer:
{reference}

Reply with ONLY the JSON object as specified above."""


def fmt_context(docs):
    parts = []
    for i, d in enumerate(docs):
        s = str(d)[:3500] + ("..." if len(str(d)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{s}")
    return "\n\n".join(parts)[:8000]


def make_req(cid, prompt):
    return {
        "custom_id": cid,
        "params": {
            "model": SONNET_MODEL, "max_tokens": 200, "temperature": 0.0,
            "system": [{"type": "text", "text": RAGCH_SYSTEM,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        },
    }


def submit(args):
    df = pd.read_parquet(TARGETS)
    df = df.dropna(subset=["base_answer"]).reset_index(drop=True)
    reqs = []
    for i, row in df.iterrows():
        cid = f"rch__row{int(i)}"
        ctx = fmt_context(list(row["retrieved_texts"]))
        prompt = RAGCH_PROMPT.format(
            question=row["question"], context=ctx,
            answer=str(row["base_answer"])[:3000],
            reference=str(row["ref"])[:2000],
        )
        reqs.append(make_req(cid, prompt))
    print(f"Built {len(reqs)} RAGChecker requests", file=sys.stderr)
    r = requests.post("https://api.anthropic.com/v1/messages/batches",
                      headers=API_HEADERS, json={"requests": reqs}, timeout=120)
    if r.status_code >= 400:
        print(f"err {r.status_code}: {r.text[:500]}", file=sys.stderr)
        r.raise_for_status()
    obj = r.json()
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"batch_id": obj["id"], "n_requests": len(reqs)}, indent=2))
    print(f"Submitted RAGChecker batch {obj['id']}", file=sys.stderr)


def poll_batch(bid):
    r = requests.get(f"https://api.anthropic.com/v1/messages/batches/{bid}",
                     headers=API_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def poll(args):
    if not STATE.exists():
        raise SystemExit("No state")
    st = json.loads(STATE.read_text())
    obj = poll_batch(st["batch_id"])
    print(f"  rch: status={obj.get('processing_status')}  counts={json.dumps(obj.get('request_counts', {}))}",
          file=sys.stderr)


def fetch(args):
    st = json.loads(STATE.read_text())
    obj = poll_batch(st["batch_id"])
    if obj.get("processing_status") != "ended" and not args.force:
        print(f"Not ended: {obj.get('processing_status')}", file=sys.stderr); return
    url = obj.get("results_url")
    r = requests.get(url, headers=API_HEADERS, timeout=300, stream=True)
    r.raise_for_status()
    with open(RESULTS, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    print(f"Saved {RESULTS}", file=sys.stderr)


def write_back(args):
    df = pd.read_parquet(TARGETS)
    df = df.dropna(subset=["base_answer"]).reset_index(drop=True)
    if "rch_hallucination" not in df.columns:
        df["rch_hallucination"] = pd.NA
    if "rch_claim_recall" not in df.columns:
        df["rch_claim_recall"] = pd.NA
    n = 0
    with open(RESULTS) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            if obj.get("result", {}).get("type") != "succeeded": continue
            try: text = obj["result"]["message"]["content"][0]["text"].strip()
            except Exception: continue
            cid = obj["custom_id"]
            m = re.match(r"rch__row(\d+)", cid)
            if not m: continue
            i = int(m.group(1))
            t = text.strip()
            if t.startswith("```"):
                t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
                t = re.sub(r"\n?```\s*$", "", t)
            try: d = json.loads(t)
            except Exception:
                mm = re.search(r"\{.*\}", t, re.DOTALL)
                if not mm: continue
                try: d = json.loads(mm.group(0))
                except Exception: continue
            sn = float(d.get("system_n_claims", 0) or 0)
            ss = float(d.get("system_n_supported_by_context", 0) or 0)
            rn = float(d.get("ref_n_claims", 0) or 0)
            rc = float(d.get("ref_n_covered_by_system", 0) or 0)
            if sn > 0:
                df.at[i, "rch_hallucination"] = float(1.0 - ss / sn)
                n += 1
            if rn > 0:
                df.at[i, "rch_claim_recall"] = float(rc / rn)
    # Need to write back to original file but indices shifted (we dropped NaN rows).
    # Save derived parquet alongside instead.
    out_path = TARGETS.with_name("targets_with_rch.parquet")
    df.to_parquet(out_path, index=False)
    print(f"Wrote {n} RAGChecker scores -> {out_path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("submit"); sub.add_parser("poll")
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-back")
    args = ap.parse_args()
    cmd = args.cmd.replace("-", "_")
    globals()[cmd](args)


if __name__ == "__main__":
    main()

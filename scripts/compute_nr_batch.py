#!/usr/bin/env python3
"""
Compute NR (Noise Robustness) for the 27-config sweep via Anthropic
Message Batches API.

NR is the CounterMem distractor-injection signal: take the base retrieved
context, inject one irrelevant document, regenerate, and compute
SAS(base_answer, noise_answer). High NR = robust to noise. The signal is
desired because evidence-bound systems should not let irrelevant text
swing the answer.

Distractor source: a random gold-evidence chunk from a DIFFERENT query in
the same dataset. This is real text (not synthetic) but topically off.

Cost: ~4050 Haiku generation calls in batch ~= $2-3 with 50% discount.
Plus subsequent SAS computation locally (no API).

Usage:
  python3 scripts/compute_nr_batch.py submit
  python3 scripts/compute_nr_batch.py poll
  python3 scripts/compute_nr_batch.py fetch
  python3 scripts/compute_nr_batch.py write-back
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-4-5"
SWEEP_DIR = REPO / "reports/neurips/exp1_sweep"
STATE_PATH = REPO / "reports/neurips/exp1_sweep_nr_state.json"
RESULTS_PATH = REPO / "reports/neurips/exp1_sweep_nr_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

PROMPT = (
    "You are a grounded RAG assistant. Answer ONLY using the provided context. "
    "If context is insufficient or contradictory, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)


def fmt_context(retrieved_texts) -> str:
    parts = []
    for i, doc in enumerate(retrieved_texts):
        d = str(doc)[:3500] + ("..." if len(str(doc)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{d}")
    return "\n\n".join(parts)[:8000]


_NR_SYSTEM = "You are a careful, grounded assistant. Answer ONLY using the provided context."


def make_request(custom_id: str, prompt: str) -> Dict:
    # cache_control on system: 90% off on cached read tokens.
    return {
        "custom_id": custom_id,
        "params": {
            "model": HAIKU_MODEL,
            "max_tokens": 256,
            "temperature": 0.0,
            "system": [{"type": "text", "text": _NR_SYSTEM,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        },
    }


def build_distractor_pool(parquet_paths: List[Path], dataset: str, *, seed: int = 0) -> List[str]:
    """Collect all unique retrieved_texts chunks across this dataset's
    sweep parquets. Used as a distractor pool: any chunk that doesn't appear
    in a query's own retrieved set is fair game as a topical distractor."""
    pool = []
    seen = set()
    for p in parquet_paths:
        if not p.stem.startswith(dataset + "_"):
            continue
        df = pd.read_parquet(p)
        for rt in df["retrieved_texts"]:
            if rt is None: continue
            for d in (list(rt) if hasattr(rt, "__len__") else []):
                d = str(d).strip()
                if not d: continue
                key = d[:200]
                if key in seen: continue
                seen.add(key)
                pool.append(d)
    rng = random.Random(int(seed))
    rng.shuffle(pool)
    return pool


def submit(args):
    parquets = sorted(SWEEP_DIR.glob("*.parquet"))
    requests_list: List[Dict] = []
    manifest: List[Dict] = []
    rng = random.Random(int(args.seed))

    # Build per-dataset distractor pool once (cached)
    pools = {}
    for ds in {p.stem.split("_")[0] for p in parquets}:
        pools[ds] = build_distractor_pool(parquets, ds, seed=args.seed)
        print(f"  pool[{ds}] = {len(pools[ds])} chunks", file=sys.stderr)

    for p in parquets:
        df = pd.read_parquet(p)
        if df.empty: continue
        ds = df["dataset"].iloc[0]
        pool = pools.get(ds, [])
        for i, row in df.iterrows():
            # Skip if already computed
            if "noise_answer" in df.columns and pd.notna(row.get("noise_answer", pd.NA)):
                continue
            base = str(row.get("base_answer", "") or "")
            rt = row.get("retrieved_texts", None)
            retrieved = list(rt) if rt is not None and hasattr(rt, "__len__") and len(rt) > 0 else []
            if not base or not retrieved or not pool:
                continue
            # Pick distractor: random from pool that doesn't overlap with retrieved
            own_keys = {str(d)[:200] for d in retrieved}
            picks = rng.sample(pool, min(20, len(pool)))
            distractor = next((c for c in picks if c[:200] not in own_keys), None)
            if distractor is None:
                continue
            # Construct context: original + distractor
            ctx_docs = list(retrieved) + [distractor]
            cid = f"{p.stem}__row{int(i)}"
            requests_list.append(make_request(
                cid,
                PROMPT.format(
                    question=str(row["question"]),
                    context=fmt_context(ctx_docs),
                )
            ))
            manifest.append({
                "custom_id": cid, "parquet": str(p), "row_idx": int(i),
                "distractor_prefix": distractor[:200],
            })

    print(f"Built {len(requests_list)} batch requests", file=sys.stderr)
    if not requests_list:
        print("Nothing to submit.", file=sys.stderr); return

    payload = {"requests": requests_list}
    r = requests.post(
        "https://api.anthropic.com/v1/messages/batches",
        headers=API_HEADERS, json=payload, timeout=120,
    )
    r.raise_for_status()
    obj = r.json()
    state = {
        "batch_id": obj["id"],
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requests": len(requests_list),
        "manifest_path": str(STATE_PATH.with_suffix(".manifest.jsonl")),
        "raw": obj,
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))
    with open(state["manifest_path"], "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"Submitted batch {obj['id']}", file=sys.stderr)


def poll_once(batch_id: str) -> Dict:
    r = requests.get(
        f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
        headers=API_HEADERS, timeout=30,
    )
    r.raise_for_status()
    return r.json()


def poll(args):
    if not STATE_PATH.exists():
        raise SystemExit("No state. Run submit first.")
    state = json.loads(STATE_PATH.read_text())
    obj = poll_once(state["batch_id"])
    print(f"Batch {state['batch_id']}: status={obj.get('processing_status')}",
          file=sys.stderr)
    print(f"  counts: {json.dumps(obj.get('request_counts', {}))}", file=sys.stderr)


def fetch(args):
    if not STATE_PATH.exists():
        raise SystemExit("No state.")
    state = json.loads(STATE_PATH.read_text())
    obj = poll_once(state["batch_id"])
    if obj.get("processing_status") != "ended":
        print(f"Not ended: {obj.get('processing_status')}", file=sys.stderr)
        if not args.force: return
    url = obj.get("results_url")
    if not url:
        raise SystemExit("No results_url")
    r = requests.get(url, headers=API_HEADERS, timeout=300, stream=True)
    r.raise_for_status()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    print(f"Saved {RESULTS_PATH}", file=sys.stderr)


def write_back(args):
    if not RESULTS_PATH.exists():
        raise SystemExit(f"No results at {RESULTS_PATH}")
    by_cid = {}
    with open(RESULTS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            by_cid[obj["custom_id"]] = obj
    print(f"Loaded {len(by_cid)} batch results", file=sys.stderr)

    state = json.loads(STATE_PATH.read_text())
    by_parquet: Dict[str, List[Dict]] = {}
    with open(state["manifest_path"]) as f:
        for line in f:
            m = json.loads(line)
            by_parquet.setdefault(m["parquet"], []).append(m)

    # Need SAS for NR computation
    from src.countermem.metrics import sas_similarity_pairs

    for parquet_str, items in by_parquet.items():
        p = Path(parquet_str)
        df = pd.read_parquet(p)
        if "noise_answer" not in df.columns:
            df["noise_answer"] = pd.NA
        if "nr" not in df.columns:
            df["nr"] = pd.NA

        pairs = []
        idx_for_pair = []
        for m in items:
            res = by_cid.get(m["custom_id"])
            if not res:
                continue
            r = res.get("result", {})
            if r.get("type") != "succeeded":
                continue
            try:
                text = r["message"]["content"][0]["text"].strip()
            except Exception:
                continue
            i = m["row_idx"]
            df.at[i, "noise_answer"] = text
            base = str(df.at[i, "base_answer"] or "")
            pairs.append((base, text))
            idx_for_pair.append(i)
        if pairs:
            sims = sas_similarity_pairs(pairs)
            for i, s in zip(idx_for_pair, sims):
                df.at[i, "nr"] = float(s)
        df.to_parquet(p, index=False)
        print(f"  {p.name}: wrote {len(idx_for_pair)} NR values", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--seed", type=int, default=42)
    sub.add_parser("poll")
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-back")
    args = ap.parse_args()
    if args.cmd == "submit": submit(args)
    elif args.cmd == "poll": poll(args)
    elif args.cmd == "fetch": fetch(args)
    elif args.cmd == "write-back": write_back(args)


if __name__ == "__main__":
    main()

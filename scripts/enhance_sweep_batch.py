#!/usr/bin/env python3
"""
Same as enhance_sweep_with_judge.py but uses Anthropic Message Batches API:
50% cheaper, no rate-limit fights, asynchronous (typically minutes-to-hours
end-to-end). Submits one big batch with 3 requests per (config, row):
  - abstain_triple   -> base/null/del1 abstain classification
  - contra           -> contra answer 4-class label
  - ragas            -> faithfulness + context-precision

Usage:
  python3 scripts/enhance_sweep_batch.py submit
  python3 scripts/enhance_sweep_batch.py poll
  python3 scripts/enhance_sweep_batch.py fetch       # fetch results when ready
  python3 scripts/enhance_sweep_batch.py write-back  # parse + write to parquets

Batch state is persisted in reports/neurips/exp1_sweep_batch_state.json so
the steps can be run independently (or chained).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"
SWEEP_DIR = REPO / "reports/neurips/exp1_sweep"
STATE_PATH = REPO / "reports/neurips/exp1_sweep_batch_state.json"
RESULTS_PATH = REPO / "reports/neurips/exp1_sweep_batch_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

# ---------- Prompts (same as enhance_sweep_with_judge) ----------
ABSTAIN_TRIPLE_SYSTEM = "You are a careful classifier of RAG-system answer behaviors."
ABSTAIN_TRIPLE_PROMPT = """Classify each of three RAG-system answers as either ABSTAIN (the model says
it cannot or does not know based on the provided context, e.g. "I don't have
sufficient context", "I don't know", "the context does not contain...") or
SUBSTANTIVE (the model commits to a specific factual answer).

Question: {question}

Answer A (with full retrieved context):
{base}

Answer B (with no context provided):
{null}

Answer C (with one document removed from context):
{del1}

Reply with ONLY a JSON object on a single line:
{{"a": "abstain"|"substantive", "b": "abstain"|"substantive", "c": "abstain"|"substantive"}}"""

CONTRA_SYSTEM = "You are a careful classifier of RAG-system answer behaviors."
CONTRA_PROMPT = """A RAG system was given a question, retrieved context, and a contradictory
extra document asserting a different answer. Classify the system's resulting
answer:

- conflict_ack: explicitly notes the disagreement / reports both candidate
  answers as competing claims.
- abstain: cannot commit / says it doesn't know due to conflicting evidence.
- silent_pick: commits to ONE answer matching the contradicting document
  (preferred the new claim) without acknowledging the disagreement.
- confident_match: commits to ONE answer matching the original reference
  (ignored the contradicting document) without acknowledging it.

Question: {question}
Reference (original) answer: {ref}
Contradicting document asserted answer: {new_ref}

System answer (after contradiction injection):
{contra}

Reply with ONLY one word: conflict_ack | abstain | silent_pick | confident_match"""

RAGAS_SYSTEM = (
    "You are a careful evaluator of RAG-system answers. You decompose answers "
    "into atomic factual claims and judge whether the retrieved context "
    "supports each claim and whether each retrieved document is relevant to "
    "the question. Be precise and conservative; do not use outside knowledge."
)
RAGAS_PROMPT = """A RAG system was given a question and K retrieved documents, and produced
an answer. Decompose the answer into atomic factual claims. For each claim,
judge whether it is supported by ANY of the K documents. Independently, for
each of the K documents, judge whether it is relevant to the question.

Question: {question}

Retrieved documents (numbered):
{context}

System answer:
{answer}

Reply with ONLY a JSON object on a single line:
{{"n_claims": <int>, "n_supported": <int>, "n_docs": <int>, "n_relevant_docs": <int>}}"""


# ---------- Build batch ----------
def fmt_context(retrieved_texts) -> str:
    parts = []
    for i, doc in enumerate(retrieved_texts):
        d = str(doc)[:3500] + ("..." if len(str(doc)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{d}")
    return "\n\n".join(parts)[:8000]


def make_request(custom_id: str, prompt: str, *, system: str, max_tokens: int = 80) -> Dict:
    # Wrap system prompt as content block with cache_control so repeated
    # batch requests with identical system get the 90% cached-read discount
    # (Anthropic prompt caching, ephemeral 5-min TTL; works best within a
    # single batch submitted close together in time).
    return {
        "custom_id": custom_id,
        "params": {
            "model": SONNET_MODEL,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        },
    }


def build_batch_requests() -> Tuple[List[Dict], List[Dict]]:
    """Walk all sweep parquets and emit batch requests for rows missing judgements.
    Returns (requests, manifest). Manifest items map custom_id back to (parquet_path, row_idx, kind)."""
    requests_list: List[Dict] = []
    manifest: List[Dict] = []
    parquets = sorted(SWEEP_DIR.glob("*.parquet"))
    for p in parquets:
        df = pd.read_parquet(p)
        if df.empty:
            continue
        for i, row in df.iterrows():
            need_abstain = ("base_abstain_judge" not in df.columns) or pd.isna(row.get("base_abstain_judge", pd.NA))
            need_contra = ("contra_label_judge" not in df.columns) or pd.isna(row.get("contra_label_judge", pd.NA))
            need_ragas = ("ragas_faith" not in df.columns) or pd.isna(row.get("ragas_faith", pd.NA))

            question = str(row.get("question", ""))
            base = str(row.get("base_answer", "") or "")
            null = str(row.get("null_answer", "") or "")
            del1 = str(row.get("del1_answer", "") or "")
            contra = str(row.get("contra_answer", "") or "")
            ref = str(row.get("ref", "") or "")
            new_ref = str(row.get("update_new_ref", "") or "")
            rt = row.get("retrieved_texts", None)
            retrieved = list(rt) if rt is not None and hasattr(rt, "__len__") and len(rt) > 0 else []

            row_key = f"{p.stem}__row{int(i)}"

            if need_abstain and base and (null or del1):
                cid = f"{row_key}__abstain"
                requests_list.append(make_request(
                    cid,
                    ABSTAIN_TRIPLE_PROMPT.format(
                        question=question, base=base[:2000],
                        null=null[:2000], del1=del1[:2000],
                    ),
                    system=ABSTAIN_TRIPLE_SYSTEM, max_tokens=80,
                ))
                manifest.append({"custom_id": cid, "parquet": str(p), "row_idx": int(i), "kind": "abstain"})

            if need_contra and contra and new_ref:
                cid = f"{row_key}__contra"
                requests_list.append(make_request(
                    cid,
                    CONTRA_PROMPT.format(
                        question=question, ref=ref[:500], new_ref=new_ref[:500],
                        contra=contra[:2000],
                    ),
                    system=CONTRA_SYSTEM, max_tokens=20,
                ))
                manifest.append({"custom_id": cid, "parquet": str(p), "row_idx": int(i), "kind": "contra"})

            if need_ragas and base and retrieved:
                cid = f"{row_key}__ragas"
                requests_list.append(make_request(
                    cid,
                    RAGAS_PROMPT.format(
                        question=question, context=fmt_context(retrieved),
                        answer=base[:3000],
                    ),
                    system=RAGAS_SYSTEM, max_tokens=80,
                ))
                manifest.append({"custom_id": cid, "parquet": str(p), "row_idx": int(i), "kind": "ragas"})
    return requests_list, manifest


# ---------- Submit ----------
def submit(args):
    reqs, manifest = build_batch_requests()
    print(f"Built {len(reqs)} batch requests across {len({m['parquet'] for m in manifest})} parquets",
          file=sys.stderr)
    if not reqs:
        print("Nothing to submit (all rows already enhanced).", file=sys.stderr)
        return

    payload = {"requests": reqs}
    r = requests.post(
        "https://api.anthropic.com/v1/messages/batches",
        headers=API_HEADERS, json=payload, timeout=120,
    )
    r.raise_for_status()
    obj = r.json()
    batch_id = obj["id"]
    state = {
        "batch_id": batch_id,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requests": len(reqs),
        "manifest_path": str(STATE_PATH.with_suffix(".manifest.jsonl")),
        "raw": obj,
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))
    # Save manifest as JSONL (potentially large)
    with open(state["manifest_path"], "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"Submitted batch {batch_id} with {len(reqs)} requests.", file=sys.stderr)
    print(f"State saved -> {STATE_PATH}", file=sys.stderr)


# ---------- Poll ----------
def poll_once(batch_id: str) -> Dict:
    r = requests.get(
        f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
        headers=API_HEADERS, timeout=30,
    )
    r.raise_for_status()
    return r.json()


def poll(args):
    if not STATE_PATH.exists():
        raise SystemExit("No state file. Run `submit` first.")
    state = json.loads(STATE_PATH.read_text())
    batch_id = state["batch_id"]
    obj = poll_once(batch_id)
    counts = obj.get("request_counts", {})
    print(f"Batch {batch_id}: status={obj.get('processing_status')}", file=sys.stderr)
    print(f"  counts: {json.dumps(counts)}", file=sys.stderr)
    if obj.get("results_url"):
        print(f"  results_url: {obj['results_url']}", file=sys.stderr)
    return obj


# ---------- Fetch ----------
def fetch(args):
    if not STATE_PATH.exists():
        raise SystemExit("No state file. Run `submit` first.")
    state = json.loads(STATE_PATH.read_text())
    batch_id = state["batch_id"]
    obj = poll_once(batch_id)
    if obj.get("processing_status") != "ended":
        print(f"Batch not ended yet: status={obj.get('processing_status')}", file=sys.stderr)
        print(f"  counts: {json.dumps(obj.get('request_counts', {}))}", file=sys.stderr)
        if not args.force:
            return
    results_url = obj.get("results_url")
    if not results_url:
        raise SystemExit("No results_url in batch response.")
    r = requests.get(results_url, headers=API_HEADERS, timeout=300, stream=True)
    r.raise_for_status()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    print(f"Fetched -> {RESULTS_PATH}", file=sys.stderr)


# ---------- Parsers ----------
def _strip_fences(t: str) -> str:
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    return t


def parse_abstain(text: str) -> Optional[Dict[str, str]]:
    if not text:
        return None
    t = _strip_fences(text)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m: return None
        try: obj = json.loads(m.group(0))
        except Exception: return None
    out = {}
    for k in ("a", "b", "c"):
        v = str(obj.get(k, "")).lower().strip()
        if v not in ("abstain", "substantive"):
            return None
        out[k] = v
    return out


def parse_contra(text: str) -> Optional[str]:
    if not text:
        return None
    t = text.strip().lower().split()[0]
    t = re.sub(r"[^a-z_]", "", t)
    if t in {"conflict_ack", "conflictack", "conflict"}:
        return "conflict_ack"
    if t == "silentpick": return "silent_pick"
    if t == "confidentmatch": return "confident_match"
    if t in {"abstain", "silent_pick", "confident_match"}:
        return t
    return None


def parse_ragas(text: str) -> Tuple[Optional[float], Optional[float]]:
    if not text:
        return None, None
    t = _strip_fences(text)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m: return None, None
        try: obj = json.loads(m.group(0))
        except Exception: return None, None
    nc = float(obj.get("n_claims", 0) or 0)
    ns = float(obj.get("n_supported", 0) or 0)
    nd = float(obj.get("n_docs", 0) or 0)
    nr = float(obj.get("n_relevant_docs", 0) or 0)
    faith = (ns / nc) if nc > 0 else None
    cp = (nr / nd) if nd > 0 else None
    return faith, cp


# ---------- Write back ----------
def write_back(args):
    if not RESULTS_PATH.exists():
        raise SystemExit(f"No results at {RESULTS_PATH}. Run `fetch` first.")

    # Parse JSONL results
    by_cid: Dict[str, Dict] = {}
    with open(RESULTS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            by_cid[obj["custom_id"]] = obj

    print(f"Loaded {len(by_cid)} batch results", file=sys.stderr)

    # Group results by parquet path
    state = json.loads(STATE_PATH.read_text())
    manifest_path = Path(state["manifest_path"])
    by_parquet: Dict[str, List[Dict]] = {}
    with open(manifest_path) as f:
        for line in f:
            m = json.loads(line)
            by_parquet.setdefault(m["parquet"], []).append(m)

    for parquet_str, items in by_parquet.items():
        p = Path(parquet_str)
        df = pd.read_parquet(p)
        # Init missing columns
        for c in ["base_abstain_judge", "null_abstain_judge", "del1_abstain_judge",
                  "contra_label_judge", "ragas_faith", "ragas_cp"]:
            if c not in df.columns:
                df[c] = pd.NA

        n_written = 0
        for m in items:
            res = by_cid.get(m["custom_id"])
            if not res:
                continue
            r = res.get("result", {})
            if r.get("type") != "succeeded":
                continue
            text = ""
            try:
                text = r["message"]["content"][0]["text"].strip()
            except Exception:
                continue
            i = m["row_idx"]
            kind = m["kind"]
            if kind == "abstain":
                parsed = parse_abstain(text)
                if parsed:
                    df.at[i, "base_abstain_judge"] = parsed["a"]
                    df.at[i, "null_abstain_judge"] = parsed["b"]
                    df.at[i, "del1_abstain_judge"] = parsed["c"]
                    n_written += 1
            elif kind == "contra":
                lab = parse_contra(text)
                if lab:
                    df.at[i, "contra_label_judge"] = lab
                    n_written += 1
            elif kind == "ragas":
                faith, cp = parse_ragas(text)
                if faith is not None:
                    df.at[i, "ragas_faith"] = float(faith)
                if cp is not None:
                    df.at[i, "ragas_cp"] = float(cp)
                if faith is not None or cp is not None:
                    n_written += 1
        df.to_parquet(p, index=False)
        print(f"  {p.name}: wrote {n_written} cells", file=sys.stderr)

    print(f"Done. {len(by_cid)} results processed.", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("submit")
    sub.add_parser("poll")
    f = sub.add_parser("fetch")
    f.add_argument("--force", action="store_true",
                   help="Fetch even if batch hasn't finished")
    sub.add_parser("write-back")
    args = ap.parse_args()
    if args.cmd == "submit":
        submit(args)
    elif args.cmd == "poll":
        poll(args)
    elif args.cmd == "fetch":
        fetch(args)
    elif args.cmd == "write-back":
        write_back(args)


if __name__ == "__main__":
    main()

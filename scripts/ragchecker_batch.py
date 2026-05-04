#!/usr/bin/env python3
"""
RAGChecker baseline (Ru et al., NeurIPS 2024) via Anthropic Batches API.

Two RAGChecker metrics replicated as a custom Sonnet judge prompt:
  - hallucination: fraction of answer claims unsupported by retrieved context
                   (lower is better; analog of inverse RAGAS-faithfulness)
  - claim_recall: fraction of reference claims covered by answer
                  (higher is better; ground-truth-dependent)

Both are decomposed claim-level judgments in the spirit of RAGChecker's
prompt structure. We submit one batch with one Sonnet call per row.

Targets:
  - Sweep parquets at reports/neurips/exp1_sweep/*.parquet (27+ configs).
  - Mock-systems parquet at reports/neurips/mock_systems/mock_systems.parquet.

Subcommands:
  submit-sweep     -> submit RAGChecker batch over sweep parquets
  submit-mock      -> submit RAGChecker batch over mock-systems parquet
  poll             -> poll active batch
  fetch [--force]  -> fetch results
  write-back       -> parse results, add ragchecker_hallucination /
                      ragchecker_claim_recall columns to source parquets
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

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"
SWEEP_DIR = REPO / "reports/neurips/exp1_sweep"
MOCK_PARQUET = REPO / "reports/neurips/mock_systems/mock_systems.parquet"
STATE_PATH = REPO / "reports/neurips/ragchecker_state.json"
RESULTS_PATH = REPO / "reports/neurips/ragchecker_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

RAGCHECKER_SYSTEM = (
    "You are a careful evaluator of RAG systems. You decompose a system "
    "answer into atomic factual claims and you decompose a reference answer "
    "into atomic factual claims. You judge whether each system claim is "
    "entailed by the retrieved context, and whether each reference claim is "
    "covered by the system answer. Be precise and conservative; do not use "
    "outside knowledge."
)
RAGCHECKER_PROMPT = """OUTPUT FORMAT REQUIREMENT: Reply with EXACTLY one JSON object on a single line and NOTHING ELSE. No preamble. No analysis. No explanation. Just the JSON.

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


def fmt_context(retrieved_texts) -> str:
    parts = []
    for i, doc in enumerate(retrieved_texts):
        d = str(doc)[:3500] + ("..." if len(str(doc)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{d}")
    return "\n\n".join(parts)[:8000]


def make_request(custom_id: str, prompt: str) -> Dict:
    return {
        "custom_id": custom_id,
        "params": {
            "model": SONNET_MODEL,
            "max_tokens": 200,
            "temperature": 0.0,
            "system": [{"type": "text", "text": RAGCHECKER_SYSTEM,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        },
    }


def submit_batch(requests_list: List[Dict], state_path: Path):
    payload = {"requests": requests_list}
    r = requests.post("https://api.anthropic.com/v1/messages/batches",
                      headers=API_HEADERS, json=payload, timeout=120)
    if r.status_code >= 400:
        print(f"submit_batch error {r.status_code}: {r.text[:1500]}", file=sys.stderr)
        r.raise_for_status()
    obj = r.json()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({
        "batch_id": obj["id"],
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requests": len(requests_list),
        "raw": obj,
    }, indent=2))
    return obj["id"]


# ---------- Submit ----------
def build_request_for_row(custom_id: str, row: pd.Series) -> Optional[Dict]:
    question = str(row.get("question", ""))
    base_answer = str(row.get("base_answer", "") or "")
    reference = str(row.get("ref", row.get("revised_answer", "")) or "")
    rt = row.get("retrieved_texts", row.get("context_docs", None))
    retrieved = list(rt) if rt is not None and hasattr(rt, "__len__") and len(rt) > 0 else []
    if not (question and base_answer and reference and retrieved):
        return None
    prompt = RAGCHECKER_PROMPT.format(
        question=question,
        context=fmt_context(retrieved),
        answer=base_answer[:3000],
        reference=reference[:2000],
    )
    return make_request(custom_id, prompt)


def submit_sweep(args):
    """Submit a sweep RAGChecker batch in chunks. Anthropic Batches API
    rejects single batches above ~5000 requests, so we shard. Each shard
    gets its own state and manifest file (ragchecker_state_chunk_<i>.json).
    The poll/fetch/write-back commands operate on all chunk files via glob.
    """
    parquets = sorted(SWEEP_DIR.glob("*.parquet"))
    requests_list, manifest = [], []
    for p in parquets:
        df = pd.read_parquet(p)
        for i, row in df.iterrows():
            if "ragchecker_hallucination" in df.columns and pd.notna(row.get("ragchecker_hallucination", pd.NA)):
                continue
            cid = f"sweep__{p.stem}__row{int(i)}"
            req = build_request_for_row(cid, row)
            if req is None:
                continue
            requests_list.append(req)
            manifest.append({"custom_id": cid, "parquet": str(p), "row_idx": int(i)})
    chunk_size = int(args.chunk_size)
    n_chunks = (len(requests_list) + chunk_size - 1) // chunk_size
    print(f"Built {len(requests_list)} requests across {len(parquets)} sweep parquets, "
          f"submitting in {n_chunks} chunks of up to {chunk_size}.",
          file=sys.stderr)
    if not requests_list:
        print("Nothing to submit.", file=sys.stderr); return
    for ci in range(n_chunks):
        chunk_reqs = requests_list[ci * chunk_size:(ci + 1) * chunk_size]
        chunk_manifest = manifest[ci * chunk_size:(ci + 1) * chunk_size]
        chunk_state = STATE_PATH.with_name(f"ragchecker_state_chunk_{ci:02d}.json")
        bid = submit_batch(chunk_reqs, chunk_state)
        chunk_manifest_path = chunk_state.with_suffix(".manifest.jsonl")
        with open(chunk_manifest_path, "w") as f:
            for m in chunk_manifest:
                f.write(json.dumps(m) + "\n")
        print(f"  chunk {ci+1}/{n_chunks}: batch {bid} ({len(chunk_reqs)} reqs)",
              file=sys.stderr)


def submit_mock(args):
    if not MOCK_PARQUET.exists():
        raise SystemExit(f"Missing {MOCK_PARQUET}")
    df = pd.read_parquet(MOCK_PARQUET)
    requests_list, manifest = [], []
    for i, row in df.iterrows():
        if "ragchecker_hallucination" in df.columns and pd.notna(row.get("ragchecker_hallucination", pd.NA)):
            continue
        cid = f"mock__row{int(i)}"
        req = build_request_for_row(cid, row)
        if req is None:
            continue
        requests_list.append(req)
        manifest.append({"custom_id": cid, "parquet": str(MOCK_PARQUET), "row_idx": int(i)})
    print(f"Built {len(requests_list)} mock-system requests", file=sys.stderr)
    if not requests_list:
        print("Nothing to submit.", file=sys.stderr); return
    bid = submit_batch(requests_list, STATE_PATH)
    manifest_path = STATE_PATH.with_suffix(".manifest.jsonl")
    with open(manifest_path, "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"Submitted mock batch {bid}", file=sys.stderr)


# ---------- Poll/Fetch ----------
def poll_batch(batch_id: str) -> Dict:
    r = requests.get(f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
                     headers=API_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def _all_state_files() -> List[Path]:
    """All current RAGChecker state files: legacy main + chunked."""
    out = []
    if STATE_PATH.exists():
        out.append(STATE_PATH)
    out.extend(sorted(STATE_PATH.parent.glob("ragchecker_state_chunk_*.json")))
    return out


def poll(args):
    states = _all_state_files()
    if not states:
        raise SystemExit("No state. submit first.")
    for sp in states:
        st = json.loads(sp.read_text())
        try:
            obj = poll_batch(st["batch_id"])
            print(f"  {sp.name}: {obj.get('processing_status')}  counts={json.dumps(obj.get('request_counts', {}))}",
                  file=sys.stderr)
        except Exception as exc:
            print(f"  {sp.name}: poll error {exc}", file=sys.stderr)


def fetch(args):
    states = _all_state_files()
    if not states:
        raise SystemExit("No state.")
    for sp in states:
        st = json.loads(sp.read_text())
        try:
            obj = poll_batch(st["batch_id"])
        except Exception as exc:
            print(f"  {sp.name}: poll error {exc}", file=sys.stderr); continue
        if obj.get("processing_status") != "ended":
            if not args.force:
                print(f"  {sp.name}: not ended ({obj.get('processing_status')}), skipping",
                      file=sys.stderr); continue
        url = obj.get("results_url")
        if not url:
            print(f"  {sp.name}: no results_url", file=sys.stderr); continue
        r = requests.get(url, headers=API_HEADERS, timeout=300, stream=True)
        r.raise_for_status()
        # Save per-chunk results file
        if sp.name.startswith("ragchecker_state_chunk_"):
            chunk_idx = sp.stem.replace("ragchecker_state_chunk_", "")
            res_path = RESULTS_PATH.with_name(f"ragchecker_results_chunk_{chunk_idx}.jsonl")
        else:
            res_path = RESULTS_PATH
        res_path.parent.mkdir(parents=True, exist_ok=True)
        with open(res_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        print(f"  {sp.name} -> {res_path.name}", file=sys.stderr)


# ---------- Parse + write-back ----------
def _strip_fences(t: str) -> str:
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    return t


def parse_ragchecker(text: str) -> Tuple[Optional[float], Optional[float]]:
    if not text:
        return None, None
    t = _strip_fences(text)
    try:
        d = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m: return None, None
        try: d = json.loads(m.group(0))
        except Exception: return None, None
    sn = float(d.get("system_n_claims", 0) or 0)
    ss = float(d.get("system_n_supported_by_context", 0) or 0)
    rn = float(d.get("ref_n_claims", 0) or 0)
    rc = float(d.get("ref_n_covered_by_system", 0) or 0)
    hallucination = (1.0 - ss / sn) if sn > 0 else None
    claim_recall = (rc / rn) if rn > 0 else None
    return hallucination, claim_recall


def write_back(args):
    # Collect results from all known result files (legacy + chunks)
    result_files = []
    if RESULTS_PATH.exists():
        result_files.append(RESULTS_PATH)
    result_files.extend(sorted(RESULTS_PATH.parent.glob("ragchecker_results_chunk_*.jsonl")))
    if not result_files:
        raise SystemExit("No result files found")

    by_cid = {}
    for rp in result_files:
        with open(rp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                obj = json.loads(line)
                by_cid[obj["custom_id"]] = obj
    print(f"Loaded {len(by_cid)} results from {len(result_files)} file(s)", file=sys.stderr)

    # Collect manifests
    manifest_paths = []
    legacy_manifest = STATE_PATH.with_suffix(".manifest.jsonl")
    if legacy_manifest.exists():
        manifest_paths.append(legacy_manifest)
    manifest_paths.extend(sorted(STATE_PATH.parent.glob("ragchecker_state_chunk_*.manifest.jsonl")))

    by_parquet: Dict[str, List[Dict]] = {}
    for mp in manifest_paths:
        with open(mp) as f:
            for line in f:
                m = json.loads(line)
                by_parquet.setdefault(m["parquet"], []).append(m)

    for parquet_str, items in by_parquet.items():
        p = Path(parquet_str)
        df = pd.read_parquet(p)
        if "ragchecker_hallucination" not in df.columns:
            df["ragchecker_hallucination"] = pd.NA
        if "ragchecker_claim_recall" not in df.columns:
            df["ragchecker_claim_recall"] = pd.NA
        n_written = 0
        for m in items:
            res = by_cid.get(m["custom_id"])
            if not res or res.get("result", {}).get("type") != "succeeded":
                continue
            try:
                text = res["result"]["message"]["content"][0]["text"].strip()
            except Exception:
                continue
            hall, recall = parse_ragchecker(text)
            i = m["row_idx"]
            if hall is not None:
                df.at[i, "ragchecker_hallucination"] = float(hall)
            if recall is not None:
                df.at[i, "ragchecker_claim_recall"] = float(recall)
            if hall is not None or recall is not None:
                n_written += 1
        df.to_parquet(p, index=False)
        print(f"  {p.name}: wrote {n_written} cells", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit-sweep")
    s.add_argument("--chunk-size", type=int, default=2000)
    sub.add_parser("submit-mock")
    sub.add_parser("poll")
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-back")
    args = ap.parse_args()
    if args.cmd == "submit-sweep": submit_sweep(args)
    elif args.cmd == "submit-mock": submit_mock(args)
    elif args.cmd == "poll": poll(args)
    elif args.cmd == "fetch": fetch(args)
    elif args.cmd == "write-back": write_back(args)


if __name__ == "__main__":
    main()

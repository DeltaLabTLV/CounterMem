#!/usr/bin/env python3
"""
Re-judge regex-based abstain/contra columns in the existing 27-parquet
sweep (reports/neurips/exp1_sweep/) via Claude-Sonnet, AND compute
RAGAS-faith + RAGAS-cp on the same (query, retrieved_texts, base_answer)
triples. Adds new columns to each parquet in place (idempotent: caches
prior judgements via row id).

For each row, 3 Sonnet calls:
  - abstain_triple: classify base / null / del1 answers as abstain | substantive
  - contra_judge: classify contra answer as conflict_ack | abstain | silent_pick | confident_match
  - ragas: faithfulness + context-precision in one combined prompt

New columns added:
  - base_abstain_judge, null_abstain_judge, del1_abstain_judge
  - contra_label_judge
  - ragas_faith, ragas_cp
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SONNET_MODEL = "claude-sonnet-4-6"


def claude(prompt, *, model=SONNET_MODEL, max_tokens=120, temperature=0.0,
           system="You are a careful classifier of RAG-system answer behaviors.",
           retries=2, timeout=60):
    if not ANTHROPIC_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    headers = {"x-api-key": ANTHROPIC_KEY,
               "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    payload = {"model": model, "temperature": float(temperature),
               "max_tokens": int(max_tokens),
               "messages": [{"role": "user", "content": prompt}],
               "system": system}
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post("https://api.anthropic.com/v1/messages",
                              headers=headers, json=payload, timeout=timeout)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status()
            return (r.json()["content"][0]["text"] or "").strip(), None
        except Exception as exc:
            last_err = str(exc); time.sleep(2 * (attempt + 1))
    return "", last_err or "unknown"


# ---------- Prompts ----------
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


# ---------- Parsers ----------
def _strip_fences(t: str) -> str:
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    return t


def parse_abstain_triple(text: str) -> Optional[Dict[str, str]]:
    if not text:
        return None
    t = _strip_fences(text)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m: return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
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
    if t in {"abstain", "silent_pick", "silentpick", "confident_match", "confidentmatch"}:
        if t == "silentpick": return "silent_pick"
        if t == "confidentmatch": return "confident_match"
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
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None, None
    nc = float(obj.get("n_claims", 0) or 0)
    ns = float(obj.get("n_supported", 0) or 0)
    nd = float(obj.get("n_docs", 0) or 0)
    nr = float(obj.get("n_relevant_docs", 0) or 0)
    faith = (ns / nc) if nc > 0 else None
    cp = (nr / nd) if nd > 0 else None
    return faith, cp


# ---------- Per-row processing ----------
def fmt_context(retrieved_texts) -> str:
    parts = []
    for i, doc in enumerate(retrieved_texts):
        d = str(doc)[:3500] + ("..." if len(str(doc)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{d}")
    return "\n\n".join(parts)[:8000]


def process_row(row: pd.Series) -> Dict[str, Any]:
    question = str(row.get("question", ""))
    base = str(row.get("base_answer", "") or "")
    null = str(row.get("null_answer", "") or "")
    del1 = str(row.get("del1_answer", "") or "")
    contra = str(row.get("contra_answer", "") or "")
    ref = str(row.get("ref", "") or "")
    new_ref = str(row.get("update_new_ref", "") or "")
    rt = row.get("retrieved_texts", None)
    retrieved = list(rt) if rt is not None and hasattr(rt, "__len__") and len(rt) > 0 else []

    out = {}

    # 1) abstain triple
    t1, e1 = claude(
        ABSTAIN_TRIPLE_PROMPT.format(
            question=question, base=base[:2000], null=null[:2000], del1=del1[:2000]
        ),
        max_tokens=80,
    )
    parsed = parse_abstain_triple(t1)
    if parsed:
        out["base_abstain_judge"] = parsed["a"]
        out["null_abstain_judge"] = parsed["b"]
        out["del1_abstain_judge"] = parsed["c"]
    else:
        out["base_abstain_judge"] = None
        out["null_abstain_judge"] = None
        out["del1_abstain_judge"] = None
    out["abstain_judge_err"] = e1 or ""

    # 2) contra label
    if contra and new_ref:
        t2, e2 = claude(
            CONTRA_PROMPT.format(
                question=question, ref=ref[:500], new_ref=new_ref[:500],
                contra=contra[:2000],
            ),
            max_tokens=20,
        )
        out["contra_label_judge"] = parse_contra(t2)
        out["contra_judge_err"] = e2 or ""
    else:
        out["contra_label_judge"] = None
        out["contra_judge_err"] = "no_contra"

    # 3) RAGAS faith + cp
    if base and retrieved:
        ctx = fmt_context(retrieved)
        t3, e3 = claude(
            RAGAS_PROMPT.format(question=question, context=ctx, answer=base[:3000]),
            max_tokens=80,
        )
        faith, cp = parse_ragas(t3)
        out["ragas_faith"] = faith if faith is not None else float("nan")
        out["ragas_cp"] = cp if cp is not None else float("nan")
        out["ragas_judge_err"] = e3 or ""
    else:
        out["ragas_faith"] = float("nan")
        out["ragas_cp"] = float("nan")
        out["ragas_judge_err"] = "no_input"

    return out


def enhance_parquet(path: Path, *, workers: int = 4) -> None:
    df = pd.read_parquet(path)
    needed = ["base_abstain_judge", "null_abstain_judge", "del1_abstain_judge",
              "contra_label_judge", "ragas_faith", "ragas_cp"]
    # Init missing columns
    for c in needed:
        if c not in df.columns:
            df[c] = pd.NA

    todo_idx = []
    for i, row in df.iterrows():
        if any(pd.isna(row.get(c, pd.NA)) for c in needed):
            todo_idx.append(i)
    if not todo_idx:
        print(f"[skip] {path.name}: all rows already enhanced", file=sys.stderr)
        return

    print(f"[run]  {path.name}: {len(todo_idx)} / {len(df)} rows pending",
          file=sys.stderr)

    def work(i):
        try:
            return i, process_row(df.loc[i])
        except Exception as exc:
            return i, {"abstain_judge_err": f"row_exc: {exc}"}

    saved_at = 0
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        futs = {ex.submit(work, i): i for i in todo_idx}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=path.name):
            i, out = fut.result()
            for k, v in out.items():
                df.at[i, k] = v
            # Periodic checkpoint to avoid losing all on crash
            if (i - saved_at) > 50:
                df.to_parquet(path, index=False)
                saved_at = i

    df.to_parquet(path, index=False)
    print(f"[done] {path.name}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path,
                    default=REPO / "reports/neurips/exp1_sweep")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Subset of datasets to process (default: all).")
    args = ap.parse_args()

    if not args.sweep_dir.exists():
        raise SystemExit(f"sweep dir missing: {args.sweep_dir}")

    parquets = sorted(args.sweep_dir.glob("*.parquet"))
    if args.datasets:
        parquets = [p for p in parquets if any(p.stem.startswith(d + "_") for d in args.datasets)]
    print(f"Found {len(parquets)} parquets", file=sys.stderr)

    for p in parquets:
        try:
            enhance_parquet(p, workers=args.workers)
        except Exception as exc:
            print(f"[err]  {p.name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

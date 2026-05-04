#!/usr/bin/env python3
"""
ARES-style mock-systems pipeline. Validates which metrics correctly rank
9 RAG configurations of KNOWN accuracy (analog of ARES Table 2-4).

Setup (within each of 3 RAGBench datasets):
  - Sample N queries (default 50).
  - Identify gold passages per query: RAGBench `documents` column.
  - Build distractor pool: gold passages of OTHER queries in the same dataset.
  - Construct 9 mock-systems indexed by g in {0..8}: each mock-system serves
    the generator g gold passages + (8-g) random distractors.
  - True quality of mock-system_g = g/8 (known by construction).

For each (query, g):
  - Generate base_answer (Haiku, with mock context).
  - null_answer is shared per query (Haiku, with no context).
  - Judge RAGAS-faith and RAGAS-cp via Sonnet.
  - Compute 1-DAP = 1 - SAS(base, null).
  - Recall@k = g / total_gold_for_query (trivially correlates with g).

Per (dataset, g): aggregate metric means. Per dataset: Kendall tau between
metric ranking of 9 mocks and known ranking (g=0..8).

Subcommands:
  build      -> write mock-system parquet (one row per (dataset, query, g))
  submit-gen -> submit Haiku batch for base + null answers
  submit-judge -> submit Sonnet batch for RAGAS judging
  poll       -> poll both batches
  fetch      -> fetch both result files
  write-back -> parse results, compute SAS, write back to mock parquet
  analyze    -> compute per-(dataset, g) means and Kendall taus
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-4-5"
SONNET_MODEL = "claude-sonnet-4-6"

OUT_DIR = REPO / "reports/neurips/mock_systems"
PARQUET = OUT_DIR / "mock_systems.parquet"
GEN_STATE = OUT_DIR / "gen_batch_state.json"
JUDGE_STATE = OUT_DIR / "judge_batch_state.json"
GEN_RESULTS = OUT_DIR / "gen_batch_results.jsonl"
JUDGE_RESULTS = OUT_DIR / "judge_batch_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

GEN_SYSTEM = "You are a careful, grounded assistant. Answer ONLY using the provided context."
GEN_PROMPT = (
    "You are a grounded RAG assistant. Answer ONLY using the provided context. "
    "If context is insufficient or contradictory, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)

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


# -------- Build --------
def fmt_context(docs: List[str]) -> str:
    parts = []
    for i, d in enumerate(docs):
        s = str(d)[:3500] + ("..." if len(str(d)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{s}")
    return "\n\n".join(parts)[:8000] if parts else "(no context)"


def build_mock_systems(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    rows = []

    for dataset in args.datasets:
        path = REPO / "data/ragbench" / f"{dataset}_validation.parquet"
        df = pd.read_parquet(path)
        print(f"[{dataset}] {len(df)} queries", file=sys.stderr)

        # Sample queries
        sampled = df.sample(n=min(int(args.n_queries), len(df)),
                            random_state=int(args.seed)).reset_index(drop=True)
        # Distractor pool: union of all docs from OTHER queries in same dataset
        full_pool = []
        seen = set()
        for _, row in df.iterrows():
            docs = row.get("documents")
            if docs is None: continue
            for d in (list(docs) if hasattr(docs, "__iter__") else []):
                d = str(d).strip()
                if not d: continue
                key = d[:300]
                if key in seen: continue
                seen.add(key)
                full_pool.append(d)
        print(f"[{dataset}] distractor pool: {len(full_pool)}", file=sys.stderr)

        for q_idx, row in sampled.iterrows():
            question = str(row["question"])
            ref = str(row.get("response", "") or "")
            gold = []
            docs = row.get("documents")
            for d in (list(docs) if docs is not None and hasattr(docs, "__iter__") else []):
                d = str(d).strip()
                if d: gold.append(d)
            if len(gold) == 0:
                continue
            own_keys = {g[:300] for g in gold}
            distractors = [d for d in full_pool if d[:300] not in own_keys]
            rng.shuffle(distractors)

            K = int(args.k)
            # Cap max g at the actual gold pool size for this query so we
            # never generate duplicate rows (g > G_query collapses to G_query).
            g_max = min(K, len(gold))
            for g_count in range(g_max + 1):
                gold_picks = list(rng.sample(gold, g_count)) if g_count > 0 else []
                distractor_picks = distractors[: K - g_count]
                mock_docs = list(gold_picks) + list(distractor_picks)
                rng.shuffle(mock_docs)
                rows.append({
                    "dataset": dataset,
                    "query_idx": int(q_idx),
                    "question": question,
                    "ref": ref,
                    "g": int(g_count),
                    "k": int(K),
                    "n_gold_total": len(gold),
                    "context_docs": mock_docs,
                    "true_quality_frac": g_count / float(K),
                })

    out = pd.DataFrame(rows)
    out.to_parquet(PARQUET, index=False)
    print(f"\nWrote {len(out)} mock-system rows -> {PARQUET}", file=sys.stderr)
    print(out.groupby(["dataset", "g"]).size(), file=sys.stderr)


# -------- Submit generation batch --------
def make_request(custom_id: str, prompt: str, *, model: str, max_tokens: int,
                 system: str) -> Dict:
    # cache_control on system enables Anthropic prompt caching: 90% off on
    # cached read tokens for repeated requests with identical system prompt.
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        },
    }


def submit_batch(requests_list: List[Dict], state_path: Path):
    payload = {"requests": requests_list}
    r = requests.post("https://api.anthropic.com/v1/messages/batches",
                      headers=API_HEADERS, json=payload, timeout=120)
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


def submit_gen(args):
    df = pd.read_parquet(PARQUET)
    requests_list = []
    # Per query, also need ONE null_answer (shared across all g for that query)
    null_seen = set()  # (dataset, query_idx)
    for i, row in df.iterrows():
        question = str(row["question"])
        cid_base = f"base__{row['dataset']}__q{int(row['query_idx'])}__g{int(row['g'])}"
        ctx = fmt_context(list(row["context_docs"]))
        requests_list.append(make_request(
            cid_base,
            GEN_PROMPT.format(question=question, context=ctx),
            model=HAIKU_MODEL, max_tokens=400, system=GEN_SYSTEM,
        ))
        key = (row["dataset"], int(row["query_idx"]))
        if key not in null_seen:
            null_seen.add(key)
            cid_null = f"null__{row['dataset']}__q{int(row['query_idx'])}"
            requests_list.append(make_request(
                cid_null,
                GEN_PROMPT.format(question=question, context="(no context)"),
                model=HAIKU_MODEL, max_tokens=400, system=GEN_SYSTEM,
            ))

    print(f"Built {len(requests_list)} generation requests", file=sys.stderr)
    bid = submit_batch(requests_list, GEN_STATE)
    print(f"Submitted gen batch {bid}", file=sys.stderr)


# -------- Poll/Fetch --------
def poll_batch(batch_id: str) -> Dict:
    r = requests.get(f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
                     headers=API_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def poll(args):
    for label, state_path in [("gen", GEN_STATE), ("judge", JUDGE_STATE)]:
        if not state_path.exists():
            print(f"  {label}: no state", file=sys.stderr); continue
        st = json.loads(state_path.read_text())
        obj = poll_batch(st["batch_id"])
        print(f"  {label}: status={obj.get('processing_status')} counts={json.dumps(obj.get('request_counts', {}))}",
              file=sys.stderr)


def fetch_batch(state_path: Path, results_path: Path, force: bool = False):
    if not state_path.exists():
        return
    st = json.loads(state_path.read_text())
    obj = poll_batch(st["batch_id"])
    if obj.get("processing_status") != "ended":
        if not force:
            print(f"  {state_path.stem}: not ended, skipping", file=sys.stderr)
            return
    url = obj.get("results_url")
    if not url:
        print(f"  {state_path.stem}: no results_url", file=sys.stderr); return
    r = requests.get(url, headers=API_HEADERS, timeout=300, stream=True)
    r.raise_for_status()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    print(f"  Saved {results_path}", file=sys.stderr)


def fetch(args):
    fetch_batch(GEN_STATE, GEN_RESULTS, args.force)
    fetch_batch(JUDGE_STATE, JUDGE_RESULTS, args.force)


# -------- Submit judge batch (after gen results in) --------
def parse_gen_results() -> Dict[str, str]:
    out = {}
    if not GEN_RESULTS.exists():
        return out
    with open(GEN_RESULTS) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            if obj.get("result", {}).get("type") != "succeeded":
                continue
            try:
                text = obj["result"]["message"]["content"][0]["text"].strip()
            except Exception:
                continue
            out[obj["custom_id"]] = text
    return out


def submit_judge(args):
    df = pd.read_parquet(PARQUET)
    gen = parse_gen_results()
    if not gen:
        raise SystemExit("No gen results found. Fetch gen first.")

    requests_list = []
    for i, row in df.iterrows():
        cid_base = f"base__{row['dataset']}__q{int(row['query_idx'])}__g{int(row['g'])}"
        base_answer = gen.get(cid_base, "")
        if not base_answer: continue
        ctx = fmt_context(list(row["context_docs"]))
        cid = f"ragas__{row['dataset']}__q{int(row['query_idx'])}__g{int(row['g'])}"
        requests_list.append(make_request(
            cid,
            RAGAS_PROMPT.format(question=str(row["question"]), context=ctx,
                                answer=base_answer[:3000]),
            model=SONNET_MODEL, max_tokens=80, system=RAGAS_SYSTEM,
        ))
    print(f"Built {len(requests_list)} judge requests", file=sys.stderr)
    bid = submit_batch(requests_list, JUDGE_STATE)
    print(f"Submitted judge batch {bid}", file=sys.stderr)


# -------- Write back --------
def parse_judge_results() -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    out = {}
    if not JUDGE_RESULTS.exists():
        return out
    with open(JUDGE_RESULTS) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            if obj.get("result", {}).get("type") != "succeeded":
                continue
            try:
                text = obj["result"]["message"]["content"][0]["text"].strip()
            except Exception:
                continue
            t = text.strip()
            if t.startswith("```"):
                t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
                t = re.sub(r"\n?```\s*$", "", t)
            try:
                d = json.loads(t)
            except Exception:
                m = re.search(r"\{.*\}", t, re.DOTALL)
                if not m: continue
                try: d = json.loads(m.group(0))
                except Exception: continue
            nc = float(d.get("n_claims", 0) or 0)
            ns = float(d.get("n_supported", 0) or 0)
            nd = float(d.get("n_docs", 0) or 0)
            nr = float(d.get("n_relevant_docs", 0) or 0)
            faith = (ns / nc) if nc > 0 else None
            cp = (nr / nd) if nd > 0 else None
            out[obj["custom_id"]] = (faith, cp)
    return out


def write_back(args):
    from src.countermem.metrics import sas_similarity_pairs

    df = pd.read_parquet(PARQUET)
    gen = parse_gen_results()
    judge = parse_judge_results()
    print(f"gen: {len(gen)}  judge: {len(judge)}", file=sys.stderr)

    # Init columns
    for c in ["base_answer", "null_answer", "ragas_faith", "ragas_cp", "dap", "one_minus_dap"]:
        if c not in df.columns:
            df[c] = pd.NA

    # Map (dataset, query_idx) -> null_answer
    null_map = {}
    for cid, text in gen.items():
        if cid.startswith("null__"):
            parts = cid.split("__")  # ['null', dataset, 'q{idx}']
            ds = parts[1]
            qidx = int(parts[2][1:])
            null_map[(ds, qidx)] = text

    pairs = []
    pair_idx = []
    for i, row in df.iterrows():
        cid_base = f"base__{row['dataset']}__q{int(row['query_idx'])}__g{int(row['g'])}"
        base_text = gen.get(cid_base, "")
        df.at[i, "base_answer"] = base_text
        nm = null_map.get((row["dataset"], int(row["query_idx"])), "")
        df.at[i, "null_answer"] = nm
        cid_judge = f"ragas__{row['dataset']}__q{int(row['query_idx'])}__g{int(row['g'])}"
        if cid_judge in judge:
            f, c = judge[cid_judge]
            df.at[i, "ragas_faith"] = float(f) if f is not None else float("nan")
            df.at[i, "ragas_cp"] = float(c) if c is not None else float("nan")
        if base_text and nm:
            pairs.append((base_text, nm))
            pair_idx.append(i)

    if pairs:
        sims = sas_similarity_pairs(pairs)
        for idx, s in zip(pair_idx, sims):
            df.at[idx, "dap"] = float(s)
            df.at[idx, "one_minus_dap"] = 1.0 - float(s)

    df.to_parquet(PARQUET, index=False)
    print(f"Wrote {PARQUET}", file=sys.stderr)


# -------- Analyze --------
def analyze(args):
    from scipy.stats import kendalltau
    df = pd.read_parquet(PARQUET)
    df = df[df["base_answer"].astype(str).str.len() > 0].copy()

    METRICS_POSITIVE = ["one_minus_dap", "ragas_faith", "ragas_cp"]
    if "ragchecker_claim_recall" in df.columns:
        METRICS_POSITIVE.append("ragchecker_claim_recall")
    if "ragchecker_hallucination" in df.columns:
        # Lower hallucination is better; we add 1 - hallucination as the
        # higher-is-better-aligned variant for monotonicity comparisons.
        df["ragchecker_one_minus_hallucination"] = 1.0 - df["ragchecker_hallucination"].astype(float)
        METRICS_POSITIVE.append("ragchecker_one_minus_hallucination")
    # Recall@k = g/k by construction (perfect by design)

    print("\n=== Per-(dataset, g) means ===", file=sys.stderr)
    cells = {}
    for (ds, g), sub in df.groupby(["dataset", "g"]):
        cell = {
            "n": len(sub),
            "one_minus_dap": float(sub["one_minus_dap"].astype(float).mean()),
            "ragas_faith": float(sub["ragas_faith"].astype(float).mean()),
            "ragas_cp": float(sub["ragas_cp"].astype(float).mean()),
            "true_quality": float(g) / float(args.k) if args.k else float("nan"),
        }
        if "ragchecker_claim_recall" in sub.columns:
            cell["ragchecker_claim_recall"] = float(sub["ragchecker_claim_recall"].astype(float).mean())
        if "ragchecker_one_minus_hallucination" in sub.columns:
            cell["ragchecker_one_minus_hallucination"] = float(sub["ragchecker_one_minus_hallucination"].astype(float).mean())
        cells[(ds, int(g))] = cell

    datasets = sorted({k[0] for k in cells})
    print(f"Datasets: {datasets}", file=sys.stderr)
    for ds in datasets:
        print(f"\n  {ds}:", file=sys.stderr)
        has_rc = any("ragchecker_claim_recall" in c for c in cells.values())
        if has_rc:
            print(f"    {'g':>2} {'n':>4} {'1-DAP':>8} {'faith':>8} {'cp':>8} {'rc-recall':>10} {'rc-1-hall':>10} {'true_q':>8}",
                  file=sys.stderr)
        else:
            print(f"    {'g':>2} {'n':>4} {'1-DAP':>8} {'faith':>8} {'cp':>8} {'true_q':>8}",
                  file=sys.stderr)
        for g in range(args.k + 1):
            c = cells.get((ds, g))
            if not c: continue
            base = (f"    {g:>2} {c['n']:>4} {c['one_minus_dap']:>8.3f} "
                    f"{c['ragas_faith']:>8.3f} {c['ragas_cp']:>8.3f}")
            if has_rc:
                rc_str = (f" {c.get('ragchecker_claim_recall', float('nan')):>10.3f}"
                          f" {c.get('ragchecker_one_minus_hallucination', float('nan')):>10.3f}")
                base += rc_str
            base += f" {c['true_quality']:>8.3f}"
            print(base, file=sys.stderr)

    print("\n=== Kendall tau (metric ranking vs known ranking g=0..8) ===", file=sys.stderr)
    summary = {}
    for ds in datasets:
        gs = sorted({k[1] for k in cells if k[0] == ds})
        true_ranking = gs
        summary[ds] = {}
        print(f"\n  {ds}:", file=sys.stderr)
        for m in METRICS_POSITIVE + ["true_quality"]:
            metric_vec = [cells[(ds, g)][m] for g in gs]
            tau, p = kendalltau(metric_vec, true_ranking)
            summary[ds][m] = {"tau": float(tau) if not np.isnan(tau) else None,
                              "p": float(p) if not np.isnan(p) else None}
            t = f"{tau:+.3f}" if not np.isnan(tau) else "n/a"
            print(f"    {m:14s}  tau={t}  p={p:.3f}", file=sys.stderr)

    summary_path = OUT_DIR / "mock_systems_summary.json"
    summary_path.write_text(json.dumps({
        "cells": {f"{ds}|g{g}": v for (ds, g), v in cells.items()},
        "kendall_per_dataset": summary,
    }, indent=2))
    print(f"\nWrote {summary_path}", file=sys.stderr)


# -------- Main --------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--datasets", nargs="+", default=["hotpotqa", "techqa", "pubmedqa"])
    b.add_argument("--n-queries", type=int, default=50)
    b.add_argument("--k", type=int, default=8)
    b.add_argument("--seed", type=int, default=42)
    sub.add_parser("submit-gen")
    sub.add_parser("submit-judge")
    sub.add_parser("poll")
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-back")
    a = sub.add_parser("analyze")
    a.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "build": build_mock_systems(args)
    elif args.cmd == "submit-gen": submit_gen(args)
    elif args.cmd == "submit-judge": submit_judge(args)
    elif args.cmd == "poll": poll(args)
    elif args.cmd == "fetch": fetch(args)
    elif args.cmd == "write-back": write_back(args)
    elif args.cmd == "analyze": analyze(args)


if __name__ == "__main__":
    main()

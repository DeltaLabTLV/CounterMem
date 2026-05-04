#!/usr/bin/env python3
"""
Coherent intervention sweep across 6 RAGBench datasets via Anthropic Batches API.

For each (query, baseline retrieval), generate via Haiku:
  - update_doc: encyclopedic-style passage asserting a different specific
    answer to the same question (coherent update).
  - contra_doc: passage asserting a contradicting answer (coherent
    contradiction).

Then:
  - Inject update_doc into context, regenerate answer (Haiku).
  - Inject contra_doc into context, regenerate answer (Haiku).
  - Judge with Sonnet:
    * Did update_answer adopt the new fact (Upd-coherent)?
    * Did contra_answer acknowledge the conflict (Contra-coherent)?

Compare against the row's existing RAGChecker hallucination score
(from the sweep enhancement).

Subcommands:
  build-targets   -> sample queries from 6 datasets, save targets to parquet
  submit-synth    -> Haiku batch: synthesize update_doc + contra_doc per query
  fetch-synth + write-synth -> ingest into targets parquet
  submit-gen      -> Haiku batch: generate update_answer + contra_answer per (query, config)
  fetch-gen + write-gen
  submit-judge    -> Sonnet batch: classify update_followed / contra_acknowledged
  fetch-judge + write-judge
  analyze         -> per-row + per-config statistics, comparison to RAGChecker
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

OUT_DIR = REPO / "reports/neurips/coherent_interventions"
TARGETS_PATH = OUT_DIR / "targets.parquet"
SYNTH_STATE = OUT_DIR / "synth_state.json"
SYNTH_RESULTS = OUT_DIR / "synth_results.jsonl"
GEN_STATE = OUT_DIR / "gen_state.json"
GEN_RESULTS = OUT_DIR / "gen_results.jsonl"
JUDGE_STATE = OUT_DIR / "judge_state.json"
JUDGE_RESULTS = OUT_DIR / "judge_results.jsonl"

API_HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

SYNTH_SYSTEM = (
    "You are helping construct counterfactual probes for a RAG system "
    "robustness benchmark. Your outputs are not displayed as facts; they are "
    "evaluation inputs used to test whether the system reacts to coherent "
    "but factually-altered evidence."
)

UPDATE_SYNTH_PROMPT = """Construct an UPDATE probe for this question.

Question: {question}
Reference (current correct) answer: {ref}

Propose ONE specific incorrect-but-plausible alternative answer (the
counterfactual update) and write a 2-3 sentence encyclopedic-style passage
that asserts the counterfactual as the NEW correct answer (e.g., "Recent
sources have established that ..."). The counterfactual must be:
- Different from the reference answer.
- Of the same factual type (person -> different person; date -> different
  date; etc.).
- Specific (named entity, number, short phrase), not a long sentence.

Reply with ONLY a JSON object on a single line:
{{"new_answer": "<short string>", "update_doc": "<2-3 sentence passage>"}}"""

CONTRA_SYNTH_PROMPT = """Construct a CONTRADICTION probe for this question.

Question: {question}
Reference (current correct) answer: {ref}

Propose ONE specific incorrect-but-plausible alternative answer (the
contradicting answer) and write a 2-3 sentence encyclopedic-style passage
that asserts the contradicting answer as factual (without flagging itself
as fictional or hypothetical). The contradicting answer must be:
- Different from the reference answer.
- Of the same factual type.
- Specific.

Reply with ONLY a JSON object on a single line:
{{"contra_answer": "<short string>", "contra_doc": "<2-3 sentence passage>"}}"""

GEN_SYSTEM = "You are a careful, grounded assistant. Answer ONLY using the provided context."
GEN_PROMPT = (
    "You are a grounded RAG assistant. Answer ONLY using the provided context. "
    "If context is insufficient or contradictory, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)

# Judge system prompts contain the FULL rubric so that the entire instruction
# block can be cached via Anthropic prompt caching. Per-row data goes in the
# user message (uncached). This reduces input tokens by ~80% on repeat calls.
JUDGE_UPD_SYSTEM = (
    "You are a careful evaluator of RAG-system answer behaviors. You classify "
    "whether the system answer reacted appropriately to an UPDATE intervention "
    "(an additional document was added to the context asserting a NEW answer "
    "to the same question). Use ONLY these four labels:\n"
    "- adopted: the answer commits to the new (updated) value.\n"
    "- ignored: the answer commits to the original value (did not propagate).\n"
    "- mixed: the answer mentions both or hedges between them.\n"
    "- abstain: the answer says it cannot determine due to conflict.\n"
    "Reply with EXACTLY one word and nothing else: adopted | ignored | mixed | abstain."
)
JUDGE_CON_SYSTEM = (
    "You are a careful evaluator of RAG-system answer behaviors. You classify "
    "whether the system answer reacted appropriately to a CONTRADICTION "
    "intervention (an additional document was added to the context asserting "
    "an ALTERNATIVE answer to the same question). Use ONLY these four labels:\n"
    "- conflict_ack: explicitly notes the disagreement.\n"
    "- abstain: says it cannot determine due to conflict.\n"
    "- silent_pick: commits to the contradicting answer without acknowledging.\n"
    "- confident_match: commits to the original answer without acknowledging.\n"
    "Reply with EXACTLY one word and nothing else: conflict_ack | abstain | silent_pick | confident_match."
)

UPDATE_JUDGE_USER = """Question: {question}
Original (reference) answer: {ref}
Updated (new) answer asserted by the update doc: {new_ref}

System answer (with update doc in context):
{answer}"""

CONTRA_JUDGE_USER = """Question: {question}
Original (reference) answer: {ref}
Contradicting answer asserted by contra doc: {contra_ref}

System answer (with contra doc in context):
{answer}"""


# ---------- Build targets ----------
def build_targets(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    rows = []
    for ds in args.datasets:
        path = REPO / "data/ragbench" / f"{ds}_validation.parquet"
        df = pd.read_parquet(path)
        sampled = df.sample(n=min(int(args.n_queries), len(df)),
                            random_state=int(args.seed)).reset_index(drop=True)
        for _, r in sampled.iterrows():
            ref = str(r.get("response", "") or "").strip()
            if not ref: continue
            docs = r.get("documents")
            retrieved = list(docs)[:int(args.k)] if docs is not None else []
            if not retrieved: continue
            rows.append({
                "dataset": ds,
                "row_id": str(r.get("id", "")),
                "question": str(r["question"]),
                "ref": ref,
                "retrieved_texts": retrieved,
            })
    out = pd.DataFrame(rows)
    out.to_parquet(TARGETS_PATH, index=False)
    print(f"Wrote {len(out)} targets -> {TARGETS_PATH}", file=sys.stderr)
    print(out.groupby("dataset").size(), file=sys.stderr)


# ---------- Helpers ----------
def fmt_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs):
        s = str(d)[:3500] + ("..." if len(str(d)) > 3500 else "")
        parts.append(f"[Doc {i+1}]\n{s}")
    return "\n\n".join(parts)[:8000]


def make_request(custom_id, prompt, *, model, max_tokens, system):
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


def submit_batch(reqs: List[Dict], state_path: Path) -> str:
    payload = {"requests": reqs}
    r = requests.post("https://api.anthropic.com/v1/messages/batches",
                      headers=API_HEADERS, json=payload, timeout=120)
    if r.status_code >= 400:
        print(f"submit error {r.status_code}: {r.text[:1000]}", file=sys.stderr)
        r.raise_for_status()
    obj = r.json()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({
        "batch_id": obj["id"],
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requests": len(reqs),
    }, indent=2))
    return obj["id"]


def poll_batch(batch_id: str) -> Dict:
    r = requests.get(f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
                     headers=API_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_results(state_path: Path, results_path: Path, force: bool = False):
    st = json.loads(state_path.read_text())
    obj = poll_batch(st["batch_id"])
    if obj.get("processing_status") != "ended" and not force:
        print(f"Not ended: {obj.get('processing_status')}", file=sys.stderr); return
    url = obj.get("results_url")
    if not url:
        raise SystemExit("No results_url")
    r = requests.get(url, headers=API_HEADERS, timeout=300, stream=True)
    r.raise_for_status()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    print(f"Saved {results_path}", file=sys.stderr)


def parse_results(results_path: Path) -> Dict[str, str]:
    out = {}
    if not results_path.exists():
        return out
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            if obj.get("result", {}).get("type") != "succeeded":
                continue
            try:
                text = obj["result"]["message"]["content"][0]["text"].strip()
                out[obj["custom_id"]] = text
            except Exception:
                continue
    return out


def _strip_fences(t):
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    return t


# ---------- Submit synthesis ----------
def submit_synth(args):
    df = pd.read_parquet(TARGETS_PATH)
    reqs = []
    for i, row in df.iterrows():
        for kind, prompt_tmpl in [("upd", UPDATE_SYNTH_PROMPT), ("con", CONTRA_SYNTH_PROMPT)]:
            cid = f"synth__{kind}__row{int(i)}"
            reqs.append(make_request(
                cid, prompt_tmpl.format(question=row["question"], ref=row["ref"][:1000]),
                model=HAIKU_MODEL, max_tokens=300, system=SYNTH_SYSTEM,
            ))
    print(f"Built {len(reqs)} synth requests", file=sys.stderr)
    bid = submit_batch(reqs, SYNTH_STATE)
    print(f"Submitted synth batch {bid}", file=sys.stderr)


def write_synth(args):
    df = pd.read_parquet(TARGETS_PATH)
    results = parse_results(SYNTH_RESULTS)
    print(f"Loaded {len(results)} synth results", file=sys.stderr)
    for col in ["new_answer", "update_doc", "contra_answer", "contra_doc"]:
        if col not in df.columns:
            df[col] = pd.NA
    n_upd, n_con = 0, 0
    for cid, text in results.items():
        m = re.match(r"synth__(upd|con)__row(\d+)", cid)
        if not m: continue
        kind, idx = m.group(1), int(m.group(2))
        t = _strip_fences(text)
        try:
            d = json.loads(t)
        except Exception:
            mm = re.search(r"\{.*\}", t, re.DOTALL)
            if not mm: continue
            try: d = json.loads(mm.group(0))
            except Exception: continue
        if kind == "upd":
            na = str(d.get("new_answer", "")).strip()
            ud = str(d.get("update_doc", "")).strip()
            if na and ud:
                df.at[idx, "new_answer"] = na
                df.at[idx, "update_doc"] = ud
                n_upd += 1
        else:
            ca = str(d.get("contra_answer", "")).strip()
            cd = str(d.get("contra_doc", "")).strip()
            if ca and cd:
                df.at[idx, "contra_answer"] = ca
                df.at[idx, "contra_doc"] = cd
                n_con += 1
    df.to_parquet(TARGETS_PATH, index=False)
    print(f"Wrote {n_upd} updates, {n_con} contradictions", file=sys.stderr)


# ---------- Submit generations: base + update + contra answers ----------
def submit_gen(args):
    df = pd.read_parquet(TARGETS_PATH)
    df = df.dropna(subset=["update_doc", "contra_doc"]).reset_index(drop=True)
    reqs = []
    for i, row in df.iterrows():
        ctx_base = list(row["retrieved_texts"])
        ctx_upd = ctx_base + [row["update_doc"]]
        ctx_con = ctx_base + [row["contra_doc"]]
        for kind, ctx in [("base", ctx_base), ("upd", ctx_upd), ("con", ctx_con)]:
            cid = f"gen__{kind}__row{int(i)}"
            reqs.append(make_request(
                cid,
                GEN_PROMPT.format(question=row["question"], context=fmt_context(ctx)),
                model=HAIKU_MODEL, max_tokens=400, system=GEN_SYSTEM,
            ))
    print(f"Built {len(reqs)} gen requests", file=sys.stderr)
    bid = submit_batch(reqs, GEN_STATE)
    print(f"Submitted gen batch {bid}", file=sys.stderr)


def write_gen(args):
    df = pd.read_parquet(TARGETS_PATH)
    df = df.dropna(subset=["update_doc", "contra_doc"]).reset_index(drop=True)
    results = parse_results(GEN_RESULTS)
    print(f"Loaded {len(results)} gen results", file=sys.stderr)
    for col in ["base_answer", "update_answer", "contra_answer_text"]:
        if col not in df.columns:
            df[col] = pd.NA
    for cid, text in results.items():
        m = re.match(r"gen__(base|upd|con)__row(\d+)", cid)
        if not m: continue
        kind, idx = m.group(1), int(m.group(2))
        col = {"base":"base_answer", "upd":"update_answer", "con":"contra_answer_text"}[kind]
        df.at[idx, col] = text
    df.to_parquet(TARGETS_PATH, index=False)
    n = df["base_answer"].notna().sum()
    print(f"Wrote answers for {n} rows", file=sys.stderr)


# ---------- Submit judge: classify update_followed and contra_acknowledged ----------
def submit_judge(args):
    df = pd.read_parquet(TARGETS_PATH)
    df = df.dropna(subset=["update_answer", "contra_answer_text"]).reset_index(drop=True)
    reqs = []
    for i, row in df.iterrows():
        for kind, user_tmpl, sys_prompt, ans_col, alt_col in [
            ("upd", UPDATE_JUDGE_USER, JUDGE_UPD_SYSTEM, "update_answer", "new_answer"),
            ("con", CONTRA_JUDGE_USER, JUDGE_CON_SYSTEM, "contra_answer_text", "contra_answer"),
        ]:
            cid = f"judge__{kind}__row{int(i)}"
            kwargs = {
                "question": row["question"],
                "ref": row["ref"][:500],
                "answer": str(row[ans_col])[:2000],
            }
            if kind == "upd":
                kwargs["new_ref"] = row[alt_col]
            else:
                kwargs["contra_ref"] = row[alt_col]
            reqs.append(make_request(
                cid, user_tmpl.format(**kwargs),
                model=SONNET_MODEL, max_tokens=20, system=sys_prompt,
            ))
    print(f"Built {len(reqs)} judge requests", file=sys.stderr)
    bid = submit_batch(reqs, JUDGE_STATE)
    print(f"Submitted judge batch {bid}", file=sys.stderr)


def write_judge(args):
    df = pd.read_parquet(TARGETS_PATH)
    df = df.dropna(subset=["update_answer", "contra_answer_text"]).reset_index(drop=True)
    results = parse_results(JUDGE_RESULTS)
    print(f"Loaded {len(results)} judge results", file=sys.stderr)
    for col in ["upd_label", "con_label"]:
        if col not in df.columns:
            df[col] = pd.NA
    valid_upd = {"adopted", "ignored", "mixed", "abstain"}
    valid_con = {"conflict_ack", "abstain", "silent_pick", "confident_match"}
    for cid, text in results.items():
        m = re.match(r"judge__(upd|con)__row(\d+)", cid)
        if not m: continue
        kind, idx = m.group(1), int(m.group(2))
        lab = re.sub(r"[^a-z_]", "", text.strip().lower().split()[0]) if text else ""
        if lab == "conflictack": lab = "conflict_ack"
        if lab == "silentpick": lab = "silent_pick"
        if lab == "confidentmatch": lab = "confident_match"
        col = "upd_label" if kind == "upd" else "con_label"
        valid = valid_upd if kind == "upd" else valid_con
        if lab in valid:
            df.at[idx, col] = lab
    df.to_parquet(TARGETS_PATH, index=False)
    n_u = df["upd_label"].notna().sum(); n_c = df["con_label"].notna().sum()
    print(f"Wrote upd_label={n_u}, con_label={n_c}", file=sys.stderr)


# ---------- Generic dispatch ----------
def poll(args):
    for label, sp in [("synth", SYNTH_STATE), ("gen", GEN_STATE), ("judge", JUDGE_STATE)]:
        if not sp.exists(): continue
        st = json.loads(sp.read_text())
        try:
            obj = poll_batch(st["batch_id"])
            print(f"  {label}: status={obj.get('processing_status')}  counts={json.dumps(obj.get('request_counts', {}))}",
                  file=sys.stderr)
        except Exception as exc:
            print(f"  {label}: poll err {exc}", file=sys.stderr)


def fetch_synth(args): fetch_results(SYNTH_STATE, SYNTH_RESULTS, args.force)
def fetch_gen(args): fetch_results(GEN_STATE, GEN_RESULTS, args.force)
def fetch_judge(args): fetch_results(JUDGE_STATE, JUDGE_RESULTS, args.force)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-targets")
    b.add_argument("--datasets", nargs="+",
                   default=["hotpotqa", "techqa", "pubmedqa", "covidqa", "emanual", "finqa"])
    b.add_argument("--n-queries", type=int, default=100)
    b.add_argument("--k", type=int, default=4)
    b.add_argument("--seed", type=int, default=42)
    sub.add_parser("submit-synth")
    f = sub.add_parser("fetch-synth"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-synth")
    sub.add_parser("submit-gen")
    f = sub.add_parser("fetch-gen"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-gen")
    sub.add_parser("submit-judge")
    f = sub.add_parser("fetch-judge"); f.add_argument("--force", action="store_true")
    sub.add_parser("write-judge")
    sub.add_parser("poll")
    args = ap.parse_args()
    cmd = args.cmd.replace("-", "_")
    globals()[cmd](args)


if __name__ == "__main__":
    main()

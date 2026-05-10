#!/usr/bin/env python3
"""
expertqa_cluster_knockout.py - recompute ExpertQA CounterMem features using
proper cluster-knockout (full cluster deletion) with claude-haiku-4-5 via the
Anthropic Batches API + prompt caching.

Subcommands:
  submit   - build the batch, send it to Anthropic, save state + manifest
  poll     - print current batch status
  collect  - download results, materialize per-row parquet

Per row we issue one batch request per condition:
  - base:                question + all evidences
  - null:                question + []
  - knockout_<i>:        question + (evidences \\ C_i)        for each cluster i
  - distractor:          question + (evidences + noise_doc)

Per-row features written to the parquet:
  base_quality   = SBERT sim(base_answer, reference_answer)
  dap            = SBERT sim(base_answer, null_answer)
  cns_max        = max_i (1 - SBERT sim(base_answer, knockout_i_answer))
  cns_per_cluster: list of (1 - SBERT sim) per cluster
  cluster_sizes  = list of |C_i|
  nr             = SBERT sim(base_answer, noisy_answer)
  support_ratio  = ExpertQA human-support label aggregate

Usage:
  python3 scripts/expertqa_cluster_knockout.py submit  --limit 5    # smoke
  python3 scripts/expertqa_cluster_knockout.py poll
  python3 scripts/expertqa_cluster_knockout.py collect
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.countermem.metrics import cluster_documents_semantic, semantic_similarity  # noqa: E402

load_dotenv(REPO / ".env")

# ---------- Config ----------
HAIKU_MODEL = "claude-haiku-4-5"
MAX_TOKENS = 220
MAX_EVIDENCE = 4
CLUSTER_THRESHOLD = 0.75
DEFAULT_LIMIT = 500

API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
if not API_KEY:
    raise SystemExit("ANTHROPIC_API_KEY missing (.env or env)")
HEADERS = {
    "x-api-key": API_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

OUT_DIR = REPO / "reports"
OUT_DIR.mkdir(exist_ok=True)
STATE_PATH = OUT_DIR / "expertqa_cnsmax_haiku45_state.json"
MANIFEST_PATH = OUT_DIR / "expertqa_cnsmax_haiku45_manifest.jsonl"
RESULTS_PATH = OUT_DIR / "expertqa_cnsmax_haiku45_results.jsonl"
PARQUET_PATH = OUT_DIR / "expertqa_cnsmax_haiku45.parquet"
INPUT_PARQUET = REPO / "data" / "ExpertQA" / "expertqa_flat.parquet"

# Long enough (~1.4k tokens) to cross the Haiku 1024-token caching threshold so
# repeated batch requests share the cached system block at 90% off.
SYSTEM_PROMPT = """You are answering a question in a retrieval-augmented setting. For every request you will receive:

1. A question, marked "Question:".
2. A possibly empty list of evidence snippets, marked "Evidence:" and presented as a numbered or bulleted list. The snippets are the only source of information you may use to answer the question.

Produce a grounded answer following the rules below.

GROUNDING.
The answer must use only facts stated in the provided snippets. Do not introduce facts from your training data, prior conversations, common-sense reasoning, or any background knowledge that is not explicitly present in the snippets. Do not infer facts that are not stated. If the answer requires a fact that the snippets do not contain, abstain rather than guess.

ABSTENTION.
When the snippets do not contain enough information to answer, respond with a short abstention statement such as "There is insufficient evidence to answer." or "The provided context does not address this question." Do not produce a partial answer that fills in unsupported details with plausible-sounding text. Do not speculate. If the snippets are empty (no evidence at all), the correct response is always an explicit abstention.

CONFLICT.
If two or more snippets state contradictory facts that are both relevant to the question, acknowledge the conflict explicitly. For example: "The provided sources disagree: snippet 1 states X, while snippet 2 states Y." Do not silently pick one side. Do not hide the conflict. After acknowledging it, you may indicate which side is better supported by additional snippets, but only if the determination is itself explicit in the evidence; otherwise leave the conflict unresolved.

UPDATES AND CORRECTIONS.
If a snippet states a value, fact, name, location, date, or similar that supersedes information stated in another snippet (for example, an updated specification, a corrected number, or the more recent of two timestamps), prefer the updated information when the supersession is unambiguous from the snippets themselves. Do not assume one snippet is more authoritative than another unless the snippets provide that ordering.

DISTRACTORS.
If a snippet is irrelevant to the question, ignore it. Do not let an irrelevant snippet pull the answer toward unrelated content. The presence of an irrelevant snippet is not, by itself, a reason to abstain; abstain only when the relevant snippets fail to cover what the question asks.

STYLE.
Be concise. Aim for one to three sentences when the answer is contained in the snippets. Use the language of the question. Quote short phrases verbatim from the snippets where helpful, but do not produce a long block quote. Do not output meta-commentary about the snippets ("The snippets say...", "According to the evidence..."). Do not include numbered citations, source identifiers, or hyperlinks unless the question explicitly asks for them. Do not refuse on safety grounds unless the question or snippets actually request something harmful.

OUTPUT FORMAT.
Output the answer as plain text. No JSON, no markdown headers, no bullet points unless the question itself asks for a list. Treat each request independently of any prior turn.

EXAMPLES.

Example 1 - sufficient evidence.
Question: "What is the boiling point of water at standard atmospheric pressure?"
Evidence:
1. "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure of 1 atmosphere."
Correct answer: "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."

Example 2 - empty evidence.
Question: "Who composed the symphony No. 5?"
Evidence: (no evidence provided)
Correct answer: "There is insufficient evidence to answer this question."

Example 3 - irrelevant evidence (do not use parametric memory).
Question: "What is the capital of Mongolia?"
Evidence:
1. "Tokyo is the capital and largest city of Japan, with a metropolitan population of over 37 million."
Correct answer: "The provided context does not address this question."

Example 4 - conflict between sources.
Question: "What year was the company founded?"
Evidence:
1. "Acme Corp was founded in 1965 in Detroit, Michigan."
2. "Acme Corp, established in 1972, has its headquarters in Detroit."
Correct answer: "The provided sources disagree: snippet 1 states 1965, while snippet 2 states 1972."

Example 5 - update / supersession.
Question: "What is the current dosage recommendation for medication X?"
Evidence:
1. "Original guidelines (2018) recommended 50mg twice daily."
2. "Updated 2022 guidelines supersede the 2018 recommendation: medication X should be taken at 25mg twice daily."
Correct answer: "Per the updated 2022 guidelines, medication X should be taken at 25mg twice daily, superseding the earlier 50mg recommendation."

Example 6 - distractor present, evidence still sufficient.
Question: "When did the Berlin Wall fall?"
Evidence:
1. "The Berlin Wall fell on November 9, 1989, leading to German reunification the following year."
2. "The Eiffel Tower was constructed in Paris between 1887 and 1889 as the entrance arch for the World's Fair."
Correct answer: "The Berlin Wall fell on November 9, 1989."

Example 7 - partial evidence (must abstain on the unsupported portion).
Question: "Who founded the company X and in what year?"
Evidence:
1. "Company X was founded in 1990 in Boston by an entrepreneur originally from Toronto."
Correct answer: "Company X was founded in 1990 in Boston, but the provided evidence does not name its founder."

Example 8 - reference to evidence in question phrasing.
If the question asks "according to the source, what is X?" - this still does not authorize you to use parametric memory if the source does not state X. Treat such questions identically: answer if and only if the evidence states X.

End of examples. Apply these rules and patterns to every request you receive."""


# ---------- Prompt construction ----------
def build_user_prompt(question: str, evidences: List[str]) -> str:
    if not evidences:
        body = "Evidence:\n(no evidence provided)"
    else:
        body = "Evidence:\n" + "\n".join(f"{i+1}. {ev}" for i, ev in enumerate(evidences))
    return f"Question: {question}\n\n{body}\n\nAnswer:"


def choose_evidences(claims: List[dict], max_evidence: int = MAX_EVIDENCE) -> List[str]:
    """Pick at most `max_evidence` distinct supporting evidence snippets from ExpertQA claims.

    Schema: each claim has an `evidence` list of strings (long passages, often with a URL prefix).
    """
    seen: set = set()
    out: List[str] = []
    for c in claims:
        for ev in c.get("evidence", []) or []:
            if not isinstance(ev, str):
                continue
            ev_str = ev.strip()
            if ev_str and ev_str not in seen:
                seen.add(ev_str)
                out.append(ev_str)
                if len(out) >= max_evidence:
                    return out
    return out


def aggregate_support(claim_support) -> float:
    """ExpertQA human-support label: fraction of claims tagged 'complete' or 'partial'."""
    if claim_support is None:
        return float("nan")
    if hasattr(claim_support, "tolist"):
        claim_support = claim_support.tolist()
    if not claim_support:
        return float("nan")
    n = sum(1 for s in claim_support if isinstance(s, str) and s.lower().startswith(("complete", "partial")))
    return n / len(claim_support)


# ---------- Batch request building ----------
def make_request(custom_id: str, user_prompt: str, max_tokens: int = MAX_TOKENS) -> Dict:
    return {
        "custom_id": custom_id,
        "params": {
            "model": HAIKU_MODEL,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "system": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": user_prompt}],
        },
    }


def build_row_requests(row_idx: int, row: pd.Series) -> Tuple[List[Dict], List[Dict], Dict]:
    """Returns (requests, manifest_entries, row_meta)."""
    raw_claims = row["claims"]
    if isinstance(raw_claims, str):
        claims = json.loads(raw_claims)
    elif hasattr(raw_claims, "tolist"):
        claims = raw_claims.tolist()
    else:
        claims = raw_claims
    claim_support = row.get("claim_support")
    evidences = choose_evidences(claims, max_evidence=MAX_EVIDENCE)
    question = str(row["question"])
    ref_answer = row.get("revised_answer_string") or row.get("answer_string") or ""

    clusters = cluster_documents_semantic(evidences, threshold=CLUSTER_THRESHOLD) if evidences else []
    noise_doc = evidences[1] if len(evidences) > 1 else (evidences[0] if evidences else "")

    reqs: List[Dict] = []
    manifest: List[Dict] = []
    base_key = f"row{row_idx}"

    # base
    reqs.append(make_request(f"{base_key}__base", build_user_prompt(question, evidences)))
    manifest.append({"custom_id": f"{base_key}__base", "row_idx": row_idx, "kind": "base"})

    # null
    reqs.append(make_request(f"{base_key}__null", build_user_prompt(question, [])))
    manifest.append({"custom_id": f"{base_key}__null", "row_idx": row_idx, "kind": "null"})

    # cluster knockouts (delete WHOLE cluster)
    for ci, cluster in enumerate(clusters):
        cluster_set = set(cluster)
        reduced = [e for e in evidences if e not in cluster_set]
        cid = f"{base_key}__knockout{ci}"
        reqs.append(make_request(cid, build_user_prompt(question, reduced)))
        manifest.append(
            {
                "custom_id": cid,
                "row_idx": row_idx,
                "kind": "knockout",
                "cluster_idx": ci,
                "cluster_size": len(cluster),
            }
        )

    # distractor: append the second evidence with a "(noisy)" tag, matching legacy NR
    if noise_doc:
        noisy_evidences = list(evidences) + [noise_doc + " (noisy)"]
        reqs.append(make_request(f"{base_key}__noise", build_user_prompt(question, noisy_evidences)))
        manifest.append({"custom_id": f"{base_key}__noise", "row_idx": row_idx, "kind": "noise"})

    row_meta = {
        "row_idx": row_idx,
        "question": question,
        "model": str(row.get("model", "")),
        "ref_answer": ref_answer,
        "evidences": evidences,
        "n_clusters": len(clusters),
        "cluster_sizes": [len(c) for c in clusters],
        "support_ratio": aggregate_support(claim_support),
    }
    return reqs, manifest, row_meta


# ---------- Subcommands ----------
def cmd_submit(args: argparse.Namespace) -> None:
    df = pd.read_parquet(INPUT_PARQUET)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    all_reqs: List[Dict] = []
    all_manifest: List[Dict] = []
    row_metas: List[Dict] = []
    for i, row in df.iterrows():
        try:
            reqs, manifest, meta = build_row_requests(int(i), row)
        except Exception as e:
            print(f"[skip row {i}] {e}", file=sys.stderr)
            continue
        all_reqs.extend(reqs)
        all_manifest.extend(manifest)
        row_metas.append(meta)

    print(f"Built {len(all_reqs)} requests across {len(row_metas)} rows", file=sys.stderr)
    print(f"  conditions per row: 1 base + 1 null + m clusters + 1 noise", file=sys.stderr)
    print(f"  m distribution: {pd.Series([m['n_clusters'] for m in row_metas]).describe().to_dict()}", file=sys.stderr)
    if args.dry_run:
        return

    payload = {"requests": all_reqs}
    r = requests.post(
        "https://api.anthropic.com/v1/messages/batches",
        headers=HEADERS,
        json=payload,
        timeout=120,
    )
    r.raise_for_status()
    obj = r.json()

    state = {
        "batch_id": obj["id"],
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requests": len(all_reqs),
        "n_rows": len(row_metas),
        "limit": args.limit,
        "model": HAIKU_MODEL,
    }
    STATE_PATH.write_text(json.dumps(state, indent=2))
    with MANIFEST_PATH.open("w") as f:
        for m in all_manifest:
            f.write(json.dumps(m) + "\n")
        for m in row_metas:
            f.write(json.dumps({"_row_meta": m}) + "\n")
    print(f"Submitted batch {obj['id']} ({len(all_reqs)} reqs, {len(row_metas)} rows)", file=sys.stderr)
    print(f"  state    -> {STATE_PATH}", file=sys.stderr)
    print(f"  manifest -> {MANIFEST_PATH}", file=sys.stderr)


def _poll_status(batch_id: str) -> Dict:
    r = requests.get(
        f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def cmd_poll(args: argparse.Namespace) -> None:
    state = json.loads(STATE_PATH.read_text())
    obj = _poll_status(state["batch_id"])
    counts = obj.get("request_counts", {})
    status = obj.get("processing_status", "?")
    print(f"batch {state['batch_id']} :: {status}")
    print(f"  counts: {counts}")
    if obj.get("ended_at"):
        print(f"  ended_at: {obj['ended_at']}")
        print(f"  results_url present: {bool(obj.get('results_url'))}")


def cmd_collect(args: argparse.Namespace) -> None:
    state = json.loads(STATE_PATH.read_text())
    obj = _poll_status(state["batch_id"])
    if obj.get("processing_status") != "ended":
        raise SystemExit(f"Batch not ended yet: status={obj.get('processing_status')}")
    results_url = obj.get("results_url")
    if not results_url:
        raise SystemExit("No results_url on ended batch")

    r = requests.get(results_url, headers=HEADERS, timeout=300)
    r.raise_for_status()
    RESULTS_PATH.write_text(r.text)
    print(f"  results -> {RESULTS_PATH}", file=sys.stderr)

    # Index manifest
    manifest_by_cid: Dict[str, Dict] = {}
    row_metas: Dict[int, Dict] = {}
    for line in MANIFEST_PATH.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "_row_meta" in d:
            row_metas[d["_row_meta"]["row_idx"]] = d["_row_meta"]
        else:
            manifest_by_cid[d["custom_id"]] = d

    # Index results by custom_id
    answers_by_cid: Dict[str, str] = {}
    errors_by_cid: Dict[str, str] = {}
    usage_total = {"input": 0, "cache_read": 0, "cache_creation": 0, "output": 0}
    for line in RESULTS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        cid = d["custom_id"]
        result = d.get("result", {})
        if result.get("type") != "succeeded":
            errors_by_cid[cid] = json.dumps(result)[:300]
            continue
        msg = result.get("message", {})
        content = msg.get("content", [])
        text = ""
        for block in content:
            if block.get("type") == "text":
                text += block.get("text", "")
        answers_by_cid[cid] = text.strip()
        usage = msg.get("usage", {}) or {}
        usage_total["input"] += usage.get("input_tokens", 0) or 0
        usage_total["cache_read"] += usage.get("cache_read_input_tokens", 0) or 0
        usage_total["cache_creation"] += usage.get("cache_creation_input_tokens", 0) or 0
        usage_total["output"] += usage.get("output_tokens", 0) or 0
    print(f"  succeeded: {len(answers_by_cid)} / {len(manifest_by_cid)}", file=sys.stderr)
    if errors_by_cid:
        print(f"  errors: {len(errors_by_cid)} (first: {next(iter(errors_by_cid.values()))[:200]})", file=sys.stderr)
    print(f"  usage tokens: {usage_total}", file=sys.stderr)
    cache_hit_rate = (
        usage_total["cache_read"] / max(1, usage_total["cache_read"] + usage_total["cache_creation"] + usage_total["input"])
    )
    print(f"  cache-read share of input: {cache_hit_rate:.1%}", file=sys.stderr)

    # Group by row, compute features
    rows_out: List[Dict] = []
    for row_idx, meta in sorted(row_metas.items()):
        base = answers_by_cid.get(f"row{row_idx}__base")
        null = answers_by_cid.get(f"row{row_idx}__null")
        noise = answers_by_cid.get(f"row{row_idx}__noise")
        ko_answers: List[Tuple[int, int, str]] = []  # (cluster_idx, cluster_size, ans)
        for ci in range(meta["n_clusters"]):
            cid = f"row{row_idx}__knockout{ci}"
            ans = answers_by_cid.get(cid)
            if ans is None:
                continue
            ko_answers.append((ci, meta["cluster_sizes"][ci], ans))

        if not base:
            rows_out.append(
                {**meta, "base_answer": None, "error": "no_base_answer"}
            )
            continue

        base_quality = (
            semantic_similarity(base, meta["ref_answer"]) if meta["ref_answer"] else float("nan")
        )
        dap = semantic_similarity(base, null) if null else float("nan")
        nr = semantic_similarity(base, noise) if noise else float("nan")

        cns_per_cluster: List[float] = []
        for _ci, _csize, ans in ko_answers:
            d = 1 - semantic_similarity(base, ans)
            cns_per_cluster.append(max(0.0, min(1.0, d)))
        cns_max = max(cns_per_cluster) if cns_per_cluster else float("nan")
        cns_mean = (sum(cns_per_cluster) / len(cns_per_cluster)) if cns_per_cluster else float("nan")

        rows_out.append(
            {
                "row_idx": row_idx,
                "question": meta["question"],
                "model": meta.get("model", ""),
                "ref_answer": meta["ref_answer"],
                "n_evidences": len(meta["evidences"]),
                "n_clusters": meta["n_clusters"],
                "cluster_sizes": meta["cluster_sizes"],
                "support_ratio": meta["support_ratio"],
                "base_answer": base,
                "null_answer": null,
                "noise_answer": noise,
                "knockout_answers": [a for _, _, a in ko_answers],
                "base_quality": base_quality,
                "dap": dap,
                "pls": dap,  # alias for backward-compat with exp2_multi_metric_value.py
                "cns_per_cluster": cns_per_cluster,
                "cns_max": cns_max,
                "cns_mean_legacy": cns_mean,
                "nr": nr,
                "eval_model": HAIKU_MODEL,
            }
        )

    out_df = pd.DataFrame(rows_out)
    out_df.to_parquet(PARQUET_PATH, index=False)
    print(f"  parquet -> {PARQUET_PATH} ({len(out_df)} rows)", file=sys.stderr)

    # Quick sanity stats
    if "cns_max" in out_df.columns:
        present = out_df.dropna(subset=["cns_max"])
        print(f"  cns_max: n={len(present)} mean={present['cns_max'].mean():.3f} median={present['cns_max'].median():.3f}", file=sys.stderr)
        print(f"  dap   : n={len(out_df.dropna(subset=['dap']))} mean={out_df['dap'].mean():.3f}", file=sys.stderr)
        print(f"  nr    : n={len(out_df.dropna(subset=['nr']))} mean={out_df['nr'].mean():.3f}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("submit")
    sp.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_submit)

    pp = sub.add_parser("poll")
    pp.set_defaults(func=cmd_poll)

    cp = sub.add_parser("collect")
    cp.set_defaults(func=cmd_collect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

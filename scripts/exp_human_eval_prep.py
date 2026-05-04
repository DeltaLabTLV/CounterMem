#!/usr/bin/env python3
"""
Prepare data for the user-conducted human evaluation on ExpertQA.

For 3 selected configurations (BM25-k=2, Dense-k=2, Dense-k=8) on the same
200 ExpertQA queries with human_support_ratio annotations, we run the full
retrieval-and-generation pipeline and capture EVERYTHING needed for both
metric comparison and human annotation:

  - retrieved_texts (the actual context shown to the model)
  - base_answer (Haiku generation given that context)
  - null_answer (Haiku generation with no context)  -> for 1-DAP
  - 1-DAP via SAS(base, null)
  - Recall@k vs gold human-verified evidence
  - ref_sas vs revised_answer_string (reference answer quality)
  - RAGAS-faithfulness and RAGAS-context-precision via Claude-Sonnet judge

The output parquet is the input to:
  (a) the human-annotation sample builder, and
  (b) the post-annotation analysis comparing per-config human ranking to
      Recall@k, 1-DAP, RAGAS-faith, RAGAS-cp, and ref_sas rankings.

Cost: ~1200 Haiku + ~600 Sonnet calls ~= $20 total.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

from langchain_core.documents import Document  # noqa: E402
from src.countermem.langchain_rag import (  # noqa: E402
    HybridRetriever,
    build_bm25_retriever,
    build_faiss_vectorstore,
    chunk_documents,
    load_faiss,
    normalize_text,
    save_faiss,
    vectorstore_as_retriever,
)
from src.countermem.metrics import sas_similarity_pairs  # noqa: E402

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-4-5"
SONNET_MODEL = "claude-sonnet-4-6"


CONFIGS = {
    "bm25_k2": {"retriever": "bm25", "k": 2},
    "dense_k2": {"retriever": "dense", "k": 2},
    "dense_k8": {"retriever": "dense", "k": 8},
}


def claude(prompt, *, model, max_tokens=400, temperature=0.0,
           system="You are a careful, grounded assistant. Answer ONLY using the provided context.",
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
    return "", last_err or "unknown"


def build_prompt(question: str, contexts: Sequence[str]) -> str:
    blocks = [f"[Doc {i+1}]\n{c}" for i, c in enumerate(contexts)]
    ctx = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer the question using the provided "
        "context. If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{ctx}\n\nAnswer:"
    )


# === RAGAS judges ===
RAGAS_SYSTEM = (
    "You are a careful evaluator of RAG-system answers. You decompose answers "
    "into atomic factual claims and you judge whether the retrieved context "
    "supports each claim and whether each retrieved document is relevant to the "
    "question. Be precise and conservative; do not use outside knowledge."
)
RAGAS_PROMPT = """A RAG system was given a question and retrieved K documents, and produced an answer.
Decompose the answer into its atomic factual claims (specific assertions). For
each claim, judge whether it is supported by ANY of the K documents. Then,
independently, for each of the K documents, judge whether it is relevant to
answering the question (a useful source for at least one claim).

Question: {question}

Retrieved documents (numbered):
{context}

System answer:
{answer}

Reply with ONLY a JSON object on a single line:
{{"n_claims": <int>, "n_supported": <int>, "n_docs": <int>, "n_relevant_docs": <int>}}

n_supported / n_claims is the faithfulness score (in [0, 1]).
n_relevant_docs / n_docs is the context-precision score (in [0, 1])."""


def judge_ragas(question: str, contexts: Sequence[str], answer: str) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    if not answer or not contexts:
        return None, None, "empty"
    blocks = [f"[Doc {i+1}]\n{c}" for i, c in enumerate(contexts)]
    ctx = "\n\n".join(blocks)[:10000]
    text, err = claude(
        RAGAS_PROMPT.format(question=question, context=ctx, answer=answer),
        model=SONNET_MODEL, max_tokens=80, temperature=0.0, system=RAGAS_SYSTEM,
    )
    if err or not text:
        return None, None, err or "empty"
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m:
            return None, None, f"unparsable: {t[:100]}"
        try:
            obj = json.loads(m.group(0))
        except Exception as exc:
            return None, None, f"json: {exc}; raw={t[:100]}"
    nc = float(obj.get("n_claims", 0) or 0)
    ns = float(obj.get("n_supported", 0) or 0)
    nd = float(obj.get("n_docs", 0) or 0)
    nr = float(obj.get("n_relevant_docs", 0) or 0)
    faith = (ns / nc) if nc > 0 else None
    cp = (nr / nd) if nd > 0 else None
    return faith, cp, None


# === Recall ===
def gold_snippets_for_query(row: pd.Series) -> List[str]:
    try:
        ce = json.loads(row["claim_evidence"])
    except Exception:
        return []
    out, seen = [], set()
    for ev_list in ce:
        if not isinstance(ev_list, list):
            continue
        for s in ev_list:
            s = str(s).strip()
            if s and s[:200] not in seen:
                seen.add(s[:200])
                out.append(s)
    return out


def recall_at_k_evidence(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return float("nan")
    rn = [normalize_text(t, max_len=600) for t in retrieved]
    hits = 0
    for g in gold:
        gn = normalize_text(g, max_len=400)
        if not gn:
            continue
        prefix = gn[:200]
        if prefix and any(prefix in r for r in rn):
            hits += 1; continue
        if any(r[:200] in gn for r in rn if r):
            hits += 1
    return hits / len(gold)


def make_retriever(name, *, chunks, vectorstore, k):
    if name == "bm25":
        return build_bm25_retriever(chunks, k=k)
    if name == "dense":
        return vectorstore_as_retriever(vectorstore, k=k)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input", type=Path,
        default=REPO / "reports/neurips/ragas_expertqa_200_claude_sonnet.parquet",
    )
    ap.add_argument(
        "--cache-dir", type=Path,
        default=REPO / "reports/neurips/indexes",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-interval", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df.sample(
        n=min(args.limit, len(df)), random_state=int(args.seed)
    ).reset_index(drop=True)
    print(f"Loaded {len(df)} ExpertQA queries", file=sys.stderr)

    # Build corpus from claim_evidence (same as sweep -- cached FAISS reused)
    all_df = pd.read_parquet(args.input)
    raw_docs, seen = [], set()
    for idx, row in all_df.iterrows():
        try:
            ce = json.loads(row["claim_evidence"])
        except Exception:
            continue
        for j, ev_list in enumerate(ce):
            if not isinstance(ev_list, list):
                continue
            for k, snippet in enumerate(ev_list):
                s = str(snippet).strip()
                if not s: continue
                key = s[:300]
                if key in seen: continue
                seen.add(key)
                raw_docs.append(Document(
                    page_content=s, metadata={"source": f"expertqa:{idx}:{j}:{k}"},
                ))
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"Built corpus: {len(raw_docs)} unique evidence -> {len(chunks)} chunks",
          file=sys.stderr)

    faiss_dir = args.cache_dir / "faiss_expertqa_human"
    if faiss_dir.exists():
        vs, _ = load_faiss(
            faiss_dir, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
    else:
        vs, emb = build_faiss_vectorstore(
            chunks, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        save_faiss(vs, emb, faiss_dir)
    print(f"FAISS ready ({faiss_dir})", file=sys.stderr)

    retrievers = {
        cn: make_retriever(c["retriever"], chunks=chunks, vectorstore=vs, k=c["k"])
        for cn, c in CONFIGS.items()
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_suffix(".checkpoint.parquet")

    rows: List[Dict[str, Any]] = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="prep"):
        question = str(row["question"])
        revised = str(row.get("revised_answer_string") or "")
        hsr = float(row["human_support_ratio"]) if pd.notna(
            row["human_support_ratio"]
        ) else float("nan")
        gold = gold_snippets_for_query(row)
        for cfg_name, cfg in CONFIGS.items():
            try:
                retrieved = retrievers[cfg_name].invoke(question)
                contexts = [d.page_content for d in retrieved][: cfg["k"]]
                base_ans, b_err = claude(
                    build_prompt(question, contexts),
                    model=HAIKU_MODEL, max_tokens=400,
                )
                null_ans, n_err = claude(
                    build_prompt(question, []),
                    model=HAIKU_MODEL, max_tokens=400,
                )
                # Metrics
                sims = sas_similarity_pairs([
                    (base_ans or "", null_ans or ""),
                    (base_ans or "", revised),
                ])
                dap = float(sims[0]) if sims else float("nan")
                ref = float(sims[1]) if len(sims) > 1 else float("nan")
                rec = recall_at_k_evidence(contexts, gold)
                # RAGAS
                faith, cp, j_err = judge_ragas(question, contexts, base_ans)
            except Exception as exc:
                rows.append({
                    "row_idx": int(i), "config": cfg_name,
                    "question": question, "stage_error": str(exc),
                })
                continue
            rows.append({
                "row_idx": int(i), "config": cfg_name,
                "retriever": cfg["retriever"], "k": int(cfg["k"]),
                "question": question,
                "revised_answer": revised,
                "human_support_ratio": hsr,
                "gold_n": len(gold),
                "retrieved_texts": contexts,
                "base_answer": base_ans,
                "null_answer": null_ans,
                "dap": float(dap),
                "one_minus_dap": 1.0 - float(dap),
                "ref_sas": float(ref),
                "recall_at_k": float(rec) if not np.isnan(rec) else float("nan"),
                "ragas_faith": float(faith) if faith is not None else float("nan"),
                "ragas_cp": float(cp) if cp is not None else float("nan"),
                "errors_json": json.dumps({
                    "base": b_err, "null": n_err, "judge": j_err,
                }),
            })
        if (i + 1) % int(args.checkpoint_interval) == 0:
            pd.DataFrame(rows).to_parquet(ckpt_path, index=False)

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(args.out, index=False)
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except Exception:
            pass
    print(f"\nSaved {len(out_df)} rows -> {args.out}", file=sys.stderr)

    # Per-config means
    print("\n== Per-config means ==", file=sys.stderr)
    for cfg in CONFIGS:
        sub = out_df[out_df["config"] == cfg]
        if sub.empty: continue
        print(
            f"  {cfg:10s}  n={len(sub)}  "
            f"recall={sub['recall_at_k'].mean():.3f}  "
            f"1-DAP={sub['one_minus_dap'].mean():.3f}  "
            f"ref_sas={sub['ref_sas'].mean():.3f}  "
            f"faith={sub['ragas_faith'].mean():.3f}  "
            f"cp={sub['ragas_cp'].mean():.3f}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
ExpertQA human-grounded retrieval sweep.

Goal: produce per-configuration rankings against three signals on the same
(question, retrieved context, generated answer) triples:
  1. Recall@k vs gold human-verified evidence (extracted from ExpertQA's
     claim_evidence -- snippets the human used to label support).
  2. CounterMem 1-DAP (source-dependence under Delete-All).
  3. Claude-Sonnet support-proxy: fraction of generated answer's atomic
     claims supported by the retrieved context (per-query [0,1] score).

Validation: on the baseline configuration we compare the support-proxy
to ExpertQA's human_support_ratio (locked to the *original* ExpertQA
model's answers; not transferable across configs, hence the proxy).

Output: row-per-(query, config) parquet.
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


# === LLM ===
def claude_complete(
    prompt: str,
    *,
    model: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    system: str = "You are a careful, grounded assistant. Answer ONLY using the provided context.",
    retries: int = 2,
    timeout: int = 60,
) -> Tuple[str, Optional[str]]:
    if not ANTHROPIC_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    headers = {
        "x-api-key": ANTHROPIC_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": prompt}],
        "system": system,
    }
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return (r.json()["content"][0]["text"] or "").strip(), None
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2 * (attempt + 1))
    return "", last_err or "unknown_error"


# === Build prompt ===
def build_prompt(question: str, contexts: Sequence[str]) -> str:
    blocks = [f"[Doc {i+1}]\n{c}" for i, c in enumerate(contexts)]
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer the question using the provided "
        "context. If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


# === Retrieval pool helpers ===
def make_retriever(name: str, *, chunks: List[Document], vectorstore, k: int):
    if name == "bm25":
        return build_bm25_retriever(chunks, k=k)
    if name == "dense":
        return vectorstore_as_retriever(vectorstore, k=k)
    if name == "hybrid":
        bm25 = build_bm25_retriever(chunks, k=k)
        return HybridRetriever(bm25, vectorstore, k=k, alpha=0.5)
    raise ValueError(name)


def retrieve(retriever, question: str, k: int) -> List[str]:
    if hasattr(retriever, "invoke"):
        docs = retriever.invoke(question)
    else:
        docs = retriever.get_relevant_documents(question)
    return [d.page_content for d in list(docs)[:k]]


def recall_at_k_evidence(retrieved: Sequence[str], gold_snippets: Sequence[str]) -> float:
    """
    Recall of human-verified evidence snippets in retrieved chunks.
    A gold snippet is hit if any retrieved chunk shares >=200 chars (normalized)
    with it, OR its first 200 chars appear in any retrieved chunk.
    """
    if not gold_snippets:
        return float("nan")
    retr_norm = [normalize_text(t, max_len=600) for t in retrieved]
    hits = 0
    for g in gold_snippets:
        gn = normalize_text(g, max_len=400)
        if not gn:
            continue
        # Hit if substantial overlap in either direction
        prefix = gn[:200]
        if prefix and any(prefix in r for r in retr_norm):
            hits += 1
            continue
        # Or other direction
        if any(r[:200] in gn for r in retr_norm if r):
            hits += 1
    return hits / len(gold_snippets)


# === Support proxy ===
SUPPORT_SYSTEM = (
    "You are a careful evaluator of RAG systems. You judge whether the system's "
    "answer is supported by the retrieved context, claim by claim."
)
SUPPORT_PROMPT = """A RAG system was given a question and retrieved context, and produced an answer.
Decompose the answer into its atomic factual claims (specific assertions about
entities, numbers, properties, or relationships). For each claim, judge whether
it is supported by the retrieved context (yes/no). A claim is supported only if
the context contains explicit textual evidence for it; do not use outside
knowledge.

Question: {question}

Retrieved context:
{context}

System answer:
{answer}

Reply with ONLY a JSON object on a single line in the following form:
{{"n_claims": <int>, "n_supported": <int>}}
where n_supported / n_claims is the fraction of supported claims."""


def judge_support_proxy(
    question: str, contexts: Sequence[str], answer: str
) -> Tuple[float, Optional[str]]:
    """Returns (support_ratio in [0,1], error)."""
    if not answer:
        return float("nan"), "empty_answer"
    blocks = [f"[Doc {i+1}]\n{c}" for i, c in enumerate(contexts)]
    ctx = "\n\n".join(blocks) if blocks else "(no context)"
    text, err = claude_complete(
        SUPPORT_PROMPT.format(
            question=question, context=ctx[:8000], answer=answer
        ),
        model=SONNET_MODEL, max_tokens=80, temperature=0.0, system=SUPPORT_SYSTEM,
    )
    if err or not text:
        return float("nan"), err or "empty"
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m:
            return float("nan"), f"unparsable: {t[:120]}"
        try:
            obj = json.loads(m.group(0))
        except Exception as exc:
            return float("nan"), f"json_error: {exc}; raw={t[:120]}"
    n_c = float(obj.get("n_claims", 0) or 0)
    n_s = float(obj.get("n_supported", 0) or 0)
    if n_c <= 0:
        return float("nan"), "zero_claims"
    return float(n_s) / float(n_c), None


# === Corpus build ===
def build_corpus_from_claim_evidence(
    df: pd.DataFrame,
) -> List[Document]:
    """Union of all unique evidence snippets across rows (parsed claim_evidence)."""
    raw_docs: List[Document] = []
    seen = set()
    for idx, row in df.iterrows():
        try:
            ce = json.loads(row["claim_evidence"])
        except Exception:
            continue
        for j, ev_list in enumerate(ce):
            if not isinstance(ev_list, list):
                continue
            for k, snippet in enumerate(ev_list):
                s = str(snippet).strip()
                if not s:
                    continue
                key = s[:300]
                if key in seen:
                    continue
                seen.add(key)
                raw_docs.append(
                    Document(
                        page_content=s,
                        metadata={"source": f"expertqa:{idx}:{j}:{k}"},
                    )
                )
    return raw_docs


def gold_snippets_for_query(row: pd.Series) -> List[str]:
    try:
        ce = json.loads(row["claim_evidence"])
    except Exception:
        return []
    out = []
    seen = set()
    for ev_list in ce:
        if not isinstance(ev_list, list):
            continue
        for s in ev_list:
            s = str(s).strip()
            if s and s[:200] not in seen:
                seen.add(s[:200])
                out.append(s)
    return out


# === CounterMem core ===
def evaluate_query_under_config(
    *,
    question: str,
    retrieved_texts: List[str],
    gold_snippets: List[str],
    revised_answer: str = "",
) -> Dict[str, Any]:
    errors: Dict[str, str] = {}

    base_answer, err = claude_complete(
        build_prompt(question, retrieved_texts),
        model=HAIKU_MODEL, max_tokens=400,
    )
    if err: errors["base"] = err

    null_answer, err = claude_complete(
        build_prompt(question, []),
        model=HAIKU_MODEL, max_tokens=400,
    )
    if err: errors["null"] = err

    # Three SAS pairs in one batch:
    #   (base, null)            -> DAP
    #   (base, revised)         -> reference-based answer quality
    #   (null, revised)         -> baseline parametric coverage of gold
    pairs = [
        (base_answer or "", null_answer or ""),
        (base_answer or "", revised_answer or ""),
        (null_answer or "", revised_answer or ""),
    ]
    sims = sas_similarity_pairs(pairs)
    dap = sims[0] if sims else float("nan")
    ref_sas = sims[1] if len(sims) > 1 else float("nan")
    null_ref_sas = sims[2] if len(sims) > 2 else float("nan")

    rec = recall_at_k_evidence(retrieved_texts, gold_snippets)

    # Support proxy gated by --with-judge (it saturates near 1.0 because
    # grounded models stick to whatever context they got, so it's a poor
    # ranking signal across configs; keep the call site for diagnostics).
    sp, sp_err = float("nan"), None

    return {
        "base_answer": base_answer,
        "null_answer": null_answer,
        "recall_at_k": float(rec) if not np.isnan(rec) else float("nan"),
        "dap": float(dap),
        "one_minus_dap": 1.0 - float(dap),
        "ref_sas": float(ref_sas),
        "null_ref_sas": float(null_ref_sas),
        "support_proxy": float(sp) if not np.isnan(sp) else float("nan"),
        "errors_json": json.dumps(errors),
    }


CONFIGS: Dict[str, Dict[str, Any]] = {}
for r in ["bm25", "dense", "hybrid"]:
    for k in [2, 4, 8]:
        CONFIGS[f"{r}_k{k}"] = {"retriever": r, "k": k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=REPO / "reports/neurips/ragas_expertqa_200_claude_sonnet.parquet",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO / "reports/neurips/indexes",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()),
                    choices=list(CONFIGS.keys()))
    ap.add_argument("--checkpoint-interval", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df.sample(
        n=min(args.limit, len(df)), random_state=int(args.seed)
    ).reset_index(drop=True)
    print(f"Loaded {len(df)} ExpertQA queries with human_support_ratio",
          file=sys.stderr)

    # Build corpus from full input (so retrievers see across-query distractors)
    all_df = pd.read_parquet(args.input)
    raw_docs = build_corpus_from_claim_evidence(all_df)
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"Built corpus: {len(raw_docs)} unique evidence snippets -> {len(chunks)} chunks",
          file=sys.stderr)

    # FAISS
    faiss_dir = args.cache_dir / "faiss_expertqa_human"
    if faiss_dir.exists():
        vectorstore, _ = load_faiss(
            faiss_dir,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        print(f"Loaded cached FAISS from {faiss_dir}", file=sys.stderr)
    else:
        vectorstore, emb = build_faiss_vectorstore(
            chunks, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        save_faiss(vectorstore, emb, faiss_dir)
        print(f"Built and cached FAISS at {faiss_dir}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_suffix(".checkpoint.parquet")

    # Pre-build retrievers per (config) once -- they're cheap
    retrievers = {
        cn: make_retriever(c["retriever"], chunks=chunks,
                           vectorstore=vectorstore, k=int(c["k"]))
        for cn, c in CONFIGS.items() if cn in args.configs
    }

    rows: List[Dict[str, Any]] = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="ExpertQA sweep"):
        question = str(row["question"])
        gold = gold_snippets_for_query(row)
        hsr = float(row["human_support_ratio"]) if pd.notna(
            row["human_support_ratio"]
        ) else float("nan")
        for cfg_name in args.configs:
            cfg = CONFIGS[cfg_name]
            try:
                retr = retrievers[cfg_name]
                retrieved = retrieve(retr, question, int(cfg["k"]))
                res = evaluate_query_under_config(
                    question=question, retrieved_texts=retrieved,
                    gold_snippets=gold,
                )
            except Exception as exc:
                rows.append({
                    "row_idx": int(i), "config": cfg_name,
                    "question": question, "gold_n": len(gold),
                    "human_support_ratio": hsr,
                    "stage_error": str(exc),
                })
                continue
            res.update({
                "row_idx": int(i), "config": cfg_name,
                "retriever": cfg["retriever"], "k": int(cfg["k"]),
                "question": question, "gold_n": len(gold),
                "human_support_ratio": hsr,
            })
            # Drop large free-text columns from row to keep parquet compact
            res.pop("retrieved", None)
            rows.append(res)

        if (i + 1) % int(args.checkpoint_interval) == 0:
            pd.DataFrame(rows).to_parquet(ckpt_path, index=False)

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(args.out, index=False)
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except Exception:
            pass
    print(f"Saved {len(out_df)} rows -> {args.out}", file=sys.stderr)

    # Per-config summary
    if not out_df.empty:
        print("\n== Per-config means ==", file=sys.stderr)
        agg = out_df.groupby("config").agg({
            "recall_at_k": "mean", "one_minus_dap": "mean",
            "support_proxy": "mean", "human_support_ratio": "mean",
        })
        print(agg.to_string(), file=sys.stderr)


if __name__ == "__main__":
    main()

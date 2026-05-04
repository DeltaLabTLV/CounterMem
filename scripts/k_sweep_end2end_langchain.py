#!/usr/bin/env python3
"""
End-to-end k-sweep on a real retriever (LangChain BM25/FAISS) with a FIXED null answer.

Why this script exists:
  PLS = Sim(base_answer, null_answer). If you run separate scripts per-k, then null_answer
  is re-generated each run and can drift even at temperature=0 (serving nondeterminism),
  shrinking or flipping the apparent k-effect. Here we compute null_answer ONCE per query
  and reuse it across all k values in the sweep.

Example (FAISS, full corpus):
  PYTHONPATH=. python3 scripts/k_sweep_end2end_langchain.py \\
    --dataset hotpotqa --limit 200 \\
    --retriever faiss --faiss-dir reports/faiss_kb_full --corpus-dir data/kb/txt \\
    --ks 2 4 6 \\
    --out reports/recomputed_20260121_ablations/end2end_hotpotqa_faiss_k_sweep_n200_basepls_fixednull.parquet
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import requests
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from src.countermem.langchain_rag import (  # noqa: E402
    build_bm25_retriever,
    build_faiss_vectorstore,
    chunk_documents,
    load_faiss,
    load_text_corpus,
    rerank_docs_simple,
    save_faiss,
    vectorstore_as_retriever,
)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def overlap_f1(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    common = len(sa & sb)
    if common == 0:
        return 0.0
    precision = common / len(sa)
    recall = common / len(sb)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def build_prompt(question: str, documents: Sequence[str]) -> str:
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def ollama_chat(prompt: str, model: str, max_tokens: int, timeout: int) -> str:
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": int(max_tokens),
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return (resp.json()["choices"][0]["message"]["content"] or "").strip()


def safe_ollama(prompt: str, model: str, max_tokens: int, timeout: int) -> Tuple[str, Optional[str]]:
    last_err: Optional[str] = None
    for t in [int(max_tokens), max(512, int(max_tokens) * 2)]:
        try:
            text = ollama_chat(prompt, model=model, max_tokens=t, timeout=timeout)
            if text.strip():
                return text, None
            last_err = "empty_response"
        except Exception as exc:
            last_err = str(exc)
    return "", last_err or "empty_response"


def retrieve_docs(retriever, question: str, *, rerank: bool, k: int) -> List[str]:
    if hasattr(retriever, "invoke"):
        docs = retriever.invoke(question)
    else:
        docs = retriever.get_relevant_documents(question)

    out: List[str] = []
    for d in docs[: int(k)]:
        if isinstance(d, str):
            out.append(d)
        else:
            out.append(getattr(d, "page_content", str(d)))

    if rerank:
        out = rerank_docs_simple(question, out)
    return out[: int(k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotpotqa", "techqa", "pubmedqa"], default="hotpotqa")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--corpus-dir", type=Path, default=Path("data/kb/txt"))
    ap.add_argument("--corpus-glob", type=str, default="*.txt")
    ap.add_argument("--max-corpus-files", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=900)
    ap.add_argument("--chunk-overlap", type=int, default=120)

    ap.add_argument("--retriever", choices=["bm25", "faiss"], default="faiss")
    ap.add_argument("--faiss-dir", type=Path, default=Path("reports/faiss_kb_full"))
    ap.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--rerank", action="store_true")

    ap.add_argument("--ks", type=int, nargs="+", required=True)

    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=180)

    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ks = sorted({int(k) for k in args.ks})
    if not ks:
        raise SystemExit("Empty --ks.")
    k_max = max(ks)

    rng = random.Random(int(args.seed))

    # Evaluation queries.
    df = pd.read_parquet(f"data/ragbench/{args.dataset}_validation.parquet")
    if args.offset:
        df = df.iloc[int(args.offset) :]
    if args.limit:
        df = df.head(int(args.limit))

    # Build retriever (configure for k_max so retrieval is done once per query).
    chunks: List[str] = []
    if args.retriever == "bm25":
        corpus_docs = load_text_corpus(args.corpus_dir, glob=args.corpus_glob, max_files=args.max_corpus_files)
        chunks = chunk_documents(corpus_docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        retr = build_bm25_retriever(chunks, k=k_max)
    else:
        if args.faiss_dir and args.faiss_dir.exists():
            vs, _ = load_faiss(args.faiss_dir, embedding_model_name=args.embedding_model)
        else:
            corpus_docs = load_text_corpus(args.corpus_dir, glob=args.corpus_glob, max_files=args.max_corpus_files)
            chunks = chunk_documents(corpus_docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
            vs, emb = build_faiss_vectorstore(chunks, embedding_model_name=args.embedding_model)
            if args.faiss_dir:
                save_faiss(vs, emb, args.faiss_dir)
        retr = vectorstore_as_retriever(vs, k=k_max)

    rows = []
    for row_idx, row in tqdm(df.iterrows(), total=len(df), desc="end2end-k-sweep"):
        question = str(row["question"])
        ref = str(row.get("response") or "")

        # FIXED per query (shared across all ks).
        null_answer, err_null = safe_ollama(build_prompt(question, []), model=args.model, max_tokens=args.max_tokens, timeout=args.timeout)

        # Retrieve ONCE at k_max, then slice for each k.
        docs_max = retrieve_docs(retr, question, rerank=bool(args.rerank), k=k_max)

        for k in ks:
            docs_k = docs_max[:k]
            base_answer, err_base = safe_ollama(
                build_prompt(question, docs_k),
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            rows.append(
                {
                    "dataset": args.dataset,
                    "row_idx": int(row_idx),
                    "k": int(k),
                    "retriever": args.retriever,
                    "rerank": bool(args.rerank),
                    "corpus_dir": str(args.corpus_dir),
                    "faiss_dir": str(args.faiss_dir) if args.retriever == "faiss" else None,
                    "chunk_size": int(args.chunk_size),
                    "chunk_overlap": int(args.chunk_overlap),
                    "num_chunks": int(len(chunks)),
                    "question": question,
                    "ref": ref,
                    "docs": docs_k,
                    "base_answer": base_answer,
                    "null_answer": null_answer,
                    "base_quality": float(overlap_f1(base_answer, ref)),
                    "pls": float(overlap_f1(base_answer, null_answer)),
                    "errors": {"base": err_base, "null": err_null},
                    "seed": int(args.seed),
                    "run_nonce": rng.randrange(10**9),
                }
            )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    # quick summary
    g = out.groupby(["k", "rerank"]).agg(n=("pls", "size"), base_quality=("base_quality", "mean"), pls=("pls", "mean"))
    print(g.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Saved {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()


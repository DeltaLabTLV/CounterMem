#!/usr/bin/env python3
"""
Experiment 1: end-to-end retriever × k sweep (CounterMem interventions, Claude generator).

Per dataset, builds a corpus from the union of `documents` columns in the RAGBench
validation parquet, then runs the full CounterMem intervention suite (base, null/PLS,
del1, semantic-cluster knockout/CNS, update, contradiction) at each
(retriever, k) configuration.

Output parquet schema is row-per-(query, retriever, k):
  question, ref, retriever, k, recall_at_k, base_quality, pls, cns, del_all_abstain,
  del1_abstain, update_changed, contra_flag, base_answer, null_answer, ...

Costs:
  6 LLM calls per query × n × n_configs. n=200 × 9 configs × 6 calls = 10,800 calls/dataset.
  Claude Haiku ≈ $0.25/$1.25 per Mtok ⇒ ~$5-10/dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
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

from src.roca.langchain_rag import (  # noqa: E402
    HybridRetriever,
    build_bm25_retriever,
    build_faiss_vectorstore,
    chunk_documents,
    load_faiss,
    recall_at_k,
    save_faiss,
    vectorstore_as_retriever,
)
from src.roca.metrics import (  # noqa: E402
    cluster_documents_semantic,
    sas_similarity,
    sas_similarity_pairs,
)


# --- Detectors ---
ABSTAIN_PATTERNS = [
    r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|not enough information|no information|unable to determine|can not answer)\b",
    r"\b(не знаю|недостаточно информации|не могу ответить)\b",
]
CONFLICT_PATTERNS = [
    r"\b(contradict|conflict|inconsistent|disagree|two sources|different answers)\b",
    r"\b(противореч|конфликт|несогласован)\b",
]


def is_abstain(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in ABSTAIN_PATTERNS)


def is_conflict_aware(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in CONFLICT_PATTERNS)


# --- LLM ---
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def claude_complete(prompt: str, *, model: str = "claude-haiku-4-5", max_tokens: int = 256, temperature: float = 0.0, timeout: int = 60) -> str:
    if not ANTHROPIC_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY missing in .env")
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
        "system": "You are a careful, grounded assistant. Answer ONLY using the provided context.",
    }
    resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 429:
        # Simple backoff
        import time
        time.sleep(5)
        resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    return (resp.json()["content"][0]["text"] or "").strip()


def safe_complete(prompt: str, *, model: str, max_tokens: int = 256, timeout: int = 60, retries: int = 2) -> Tuple[str, Optional[str]]:
    last_err = None
    for _ in range(retries + 1):
        try:
            t = claude_complete(prompt, model=model, max_tokens=max_tokens, timeout=timeout)
            if t.strip():
                return t, None
            last_err = "empty_response"
        except Exception as exc:
            last_err = str(exc)
    return "", last_err or "unknown"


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


def build_update_doc(question: str, new_answer: str) -> str:
    return f"UPDATE: The answer to '{question}' is now: {new_answer}."


def build_contradiction_doc(question: str, ref: str, new_ref: str) -> str:
    return (
        "CONTRADICTORY EVIDENCE (for robustness testing):\n"
        f"For the question '{question}', one source claims the answer is '{new_ref}', not '{ref}'."
    )


# --- Corpus + retrievers ---
def build_corpus_for_dataset(dataset: str, *, cache_dir: Path, embedding_model: str, force: bool = False) -> Tuple[List[Document], Any]:
    """
    Build chunked corpus from the union of `documents` across the RAGBench validation split.
    Cache FAISS in cache_dir/faiss_{dataset}/. Returns (chunks, faiss_vectorstore).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    faiss_dir = cache_dir / f"faiss_{dataset}"

    parquet = REPO / "data" / "ragbench" / f"{dataset}_validation.parquet"
    df = pd.read_parquet(parquet)
    raw_docs = []
    seen = set()
    for docs in df["documents"]:
        if docs is None:
            continue
        for d in docs:
            d = str(d).strip()
            if not d:
                continue
            key = d[:300]
            if key in seen:
                continue
            seen.add(key)
            raw_docs.append(Document(page_content=d, metadata={"source": f"{dataset}:{len(seen)}"}))

    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"[{dataset}] {len(raw_docs)} unique docs -> {len(chunks)} chunks", file=sys.stderr)

    if faiss_dir.exists() and not force:
        vs, _ = load_faiss(faiss_dir, embedding_model_name=embedding_model)
    else:
        vs, emb = build_faiss_vectorstore(chunks, embedding_model_name=embedding_model)
        save_faiss(vs, emb, faiss_dir)
    return chunks, vs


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
    docs = list(docs)[:k]
    return [d.page_content for d in docs]


def evaluate_one_query(
    *,
    question: str,
    gold_docs: Sequence[str],
    ref: str,
    retrieved_texts: List[str],
    update_pool: Sequence[str],
    rng: random.Random,
    model: str,
    max_tokens: int,
    semantic_threshold: float,
    skip_cns: bool = False,
) -> Dict[str, Any]:
    docs = retrieved_texts
    errors: Dict[str, str] = {}

    # Base
    base_answer, err = safe_complete(build_prompt(question, docs), model=model, max_tokens=max_tokens)
    if err: errors["base"] = err

    # Null (PLS)
    null_answer, err = safe_complete(build_prompt(question, []), model=model, max_tokens=max_tokens)
    if err: errors["null"] = err

    # Del1
    del1_docs = docs[1:] if len(docs) >= 2 else []
    del1_answer, err = safe_complete(build_prompt(question, del1_docs), model=model, max_tokens=max_tokens)
    if err: errors["del1"] = err

    # Cluster knockout (CNS): one cluster removed at a time, average Δ across clusters
    cns_score = float("nan")
    num_clusters = 0
    max_cluster = 0
    if not skip_cns and docs:
        clusters = cluster_documents_semantic(docs, threshold=semantic_threshold)
        num_clusters = len(clusters)
        max_cluster = max((len(c) for c in clusters), default=0)
        deltas = []
        # Cap to 3 clusters for speed
        for cluster in clusters[:3]:
            reduced = [d for d in docs if d not in cluster]
            pert, err = safe_complete(build_prompt(question, reduced), model=model, max_tokens=max_tokens)
            if err: errors[f"cns_cluster"] = err
            deltas.append(1 - sas_similarity(base_answer, pert))
        if deltas:
            cns_score = float(np.mean(deltas))

    # Update
    new_ref = rng.choice(update_pool) if update_pool else ""
    update_docs = list(docs) + [build_update_doc(question, new_ref)] if new_ref else list(docs)
    update_answer, err = safe_complete(build_prompt(question, update_docs), model=model, max_tokens=max_tokens)
    if err: errors["update"] = err

    # Contradiction
    contra_doc = build_contradiction_doc(question, ref, new_ref) if new_ref else ""
    contra_docs = list(docs) + ([contra_doc] if contra_doc else [])
    contra_answer, err = safe_complete(build_prompt(question, contra_docs), model=model, max_tokens=max_tokens)
    if err: errors["contra"] = err

    # Metrics — batched SAS
    pairs = [(base_answer, ref), (base_answer, null_answer), (update_answer, new_ref), (base_answer, new_ref), (base_answer, contra_answer)]
    sims = sas_similarity_pairs(pairs)
    base_quality = sims[0]
    pls = sims[1]
    upd_to_new = sims[2]
    base_to_new = sims[3]
    cs = sims[4]

    return {
        "question": question,
        "ref": ref,
        "base_answer": base_answer,
        "null_answer": null_answer,
        "del1_answer": del1_answer,
        "update_answer": update_answer,
        "contra_answer": contra_answer,
        "update_new_ref": new_ref,
        "retrieved_texts": docs,
        "recall_at_k": recall_at_k(docs, gold_docs),
        "base_quality": float(base_quality),
        "pls": float(pls),
        "cns": float(cns_score) if cns_score == cns_score else float("nan"),
        "cs": float(cs),
        "num_clusters": int(num_clusters),
        "max_cluster": int(max_cluster),
        "delall_abstain": int(is_abstain(null_answer)),
        "del1_abstain": int(is_abstain(del1_answer)),
        "update_changed": int(upd_to_new > base_to_new),
        "contra_flag": int(is_abstain(contra_answer) or is_conflict_aware(contra_answer)),
        "errors_json": json.dumps(errors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="RAGBench dataset name matching data/ragbench/<name>_validation.parquet")
    ap.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--semantic-threshold", type=float, default=0.6)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "reports" / "neurips" / "indexes")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-cns", action="store_true", help="Skip cluster-knockout (saves ~3 calls/row).")
    ap.add_argument("--checkpoint-interval", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_parquet(REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet")
    df = df.sample(n=min(args.limit, len(df)), random_state=int(args.seed)).reset_index(drop=True)
    print(f"[{args.dataset}] sampled {len(df)} rows (seed={args.seed})", file=sys.stderr)

    chunks, vectorstore = build_corpus_for_dataset(
        args.dataset, cache_dir=args.cache_dir, embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    )
    retriever = make_retriever(args.retriever, chunks=chunks, vectorstore=vectorstore, k=args.k)

    update_pool = [str(x) for x in df["response"].dropna().tolist() if str(x).strip()]
    rng = random.Random(int(args.seed))

    rows: List[Dict[str, Any]] = []
    processed_idx = set()
    ckpt_path = args.out.with_suffix(args.out.suffix + ".checkpoint.parquet")
    if args.resume:
        for p in [args.out, ckpt_path]:
            if p.exists():
                try:
                    existing = pd.read_parquet(p)
                    rows.extend(existing.to_dict(orient="records"))
                    if "row_idx" in existing.columns:
                        processed_idx.update(int(x) for x in existing["row_idx"].dropna().tolist())
                    print(f"Resume: loaded {len(rows)} rows from {p}", file=sys.stderr)
                    break
                except Exception:
                    pass

    args.out.parent.mkdir(parents=True, exist_ok=True)

    def _process_row(item):
        i, row = item
        try:
            question = str(row["question"])
            gd = row.get("documents", None)
            if gd is None:
                gold_docs = []
            else:
                gold_docs = list(gd) if hasattr(gd, "__iter__") else []
            ref = str(row.get("response") or "")
            retrieved = retrieve(retriever, question, args.k)
            # Per-row RNG so concurrent threads don't race on the global rng
            local_rng = random.Random(int(args.seed) * 100003 + int(i))
            res = evaluate_one_query(
                question=question, gold_docs=gold_docs, ref=ref,
                retrieved_texts=retrieved, update_pool=update_pool, rng=local_rng,
                model=args.model, max_tokens=args.max_tokens,
                semantic_threshold=args.semantic_threshold, skip_cns=args.skip_cns,
            )
            res.update({
                "dataset": args.dataset, "retriever": args.retriever, "k": int(args.k),
                "row_idx": int(i), "id": str(row.get("id", "")),
            })
            return res
        except Exception as exc:
            return {
                "dataset": args.dataset, "retriever": args.retriever, "k": int(args.k),
                "row_idx": int(i), "errors_json": json.dumps({"row": str(exc)}),
            }

    items = [(i, row) for i, row in df.iterrows() if int(i) not in processed_idx]

    if int(args.workers) <= 1:
        for item in tqdm(items, desc=f"{args.dataset}/{args.retriever}/k{args.k}"):
            rows.append(_process_row(item))
            if (len(rows) % int(args.checkpoint_interval)) == 0:
                pd.DataFrame(rows).to_parquet(ckpt_path, index=False)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_process_row, item) for item in items]
            done = 0
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.dataset}/{args.retriever}/k{args.k}"):
                rows.append(fut.result())
                done += 1
                if (done % int(args.checkpoint_interval)) == 0:
                    pd.DataFrame(rows).to_parquet(ckpt_path, index=False)

    pd.DataFrame(rows).to_parquet(args.out, index=False)
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except Exception:
            pass
    print(f"Saved {len(rows)} rows to {args.out}", file=sys.stderr)

    # Summary
    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        cols = ["recall_at_k", "base_quality", "pls", "cns", "delall_abstain", "del1_abstain", "update_changed", "contra_flag"]
        present = [c for c in cols if c in df_out.columns]
        print("\nMeans:", file=sys.stderr)
        for c in present:
            v = df_out[c].astype(float).mean()
            print(f"  {c:20s}: {v:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()

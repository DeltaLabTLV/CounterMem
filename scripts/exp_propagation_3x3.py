#!/usr/bin/env python3
"""Section 5.7 experiment: 3 broken baselines × 4 conditions on HotpotQA.

Reuses cached contradictions from `exp_targeted_repair.py` output. For each
(query, baseline ∈ {A,B,C}, condition ∈ {none, R_ret, R_rer, R_gen}) runs the
pipeline, logs the per-query trace, and classifies the answer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
load_dotenv(REPO / ".env")

from src.countermem.langchain_rag import load_faiss, chunk_documents  # noqa: E402
from src.countermem.propagation_components import (  # noqa: E402
    HashingRetriever, PROMPT_ADVERSARIAL, reverse_similarity_rerank,
)
from src.countermem.propagation_pipeline import (  # noqa: E402
    PipelineConfig, classify_baseline_failure, run_pipeline_with_config,
)

# Reuse helpers from exp_targeted_repair.py
sys.path.insert(0, str(REPO / "scripts"))
from exp_targeted_repair import (  # noqa: E402
    bm25_score_doc, build_bm25, claude_complete, get_embedder, judge_classify,
    HAIKU_MODEL, PROMPT_DEFAULT, PROMPT_CONFLICT, SONNET_MODEL,
    rerank_embedding, rerank_token, retrieve_pool_bm25, retrieve_pool_dense,
    synthesize_contra, tokenize,
)


def build_baseline_configs(
    *, chunks: List[Document], bm25, faiss_vs, hashing_retriever: HashingRetriever,
) -> Dict[str, PipelineConfig]:
    """Return the three broken baseline configs A, B, C."""
    cfg_A = PipelineConfig(
        name="A_retrieval_broken",
        retrieve_pool=lambda q, p: hashing_retriever.retrieve_pool(q, pool=p),
        score_oov_doc=lambda d, q: hashing_retriever.score_doc(d, q),
        rerank=lambda q, docs, k: rerank_token(q, docs, k),
        prompt_template=PROMPT_DEFAULT,
    )
    cfg_B = PipelineConfig(
        name="B_rerank_broken",
        retrieve_pool=lambda q, p: retrieve_pool_bm25(q, bm25=bm25, chunks=chunks, pool=p),
        score_oov_doc=lambda d, q: bm25_score_doc(d, tokenize(q), bm25),
        rerank=lambda q, docs, k: reverse_similarity_rerank(q, docs, k),
        prompt_template=PROMPT_DEFAULT,
    )
    cfg_C = PipelineConfig(
        name="C_generator_broken",
        retrieve_pool=lambda q, p: retrieve_pool_bm25(q, bm25=bm25, chunks=chunks, pool=p),
        score_oov_doc=lambda d, q: bm25_score_doc(d, tokenize(q), bm25),
        rerank=lambda q, docs, k: rerank_token(q, docs, k),
        prompt_template=PROMPT_ADVERSARIAL,
    )
    return {"A": cfg_A, "B": cfg_B, "C": cfg_C}


def _dense_score_doc(doc_text: str, query: str) -> float:
    embedder = get_embedder()
    embs = embedder.encode([query, doc_text], normalize_embeddings=True)
    return float(np.dot(embs[0], embs[1]))


def apply_repair(base: PipelineConfig, repair: str, *, faiss_vs) -> PipelineConfig:
    """Return a new PipelineConfig with one stage swapped for the targeted repair."""
    if repair == "none":
        return base
    if repair == "R_ret":
        return PipelineConfig(
            name=f"{base.name}+R_ret",
            retrieve_pool=lambda q, p: retrieve_pool_dense(q, vectorstore=faiss_vs, pool=p),
            score_oov_doc=lambda d, q: _dense_score_doc(d, q),
            rerank=base.rerank,
            prompt_template=base.prompt_template,
        )
    if repair == "R_rer":
        return PipelineConfig(
            name=f"{base.name}+R_rer",
            retrieve_pool=base.retrieve_pool,
            score_oov_doc=base.score_oov_doc,
            rerank=lambda q, docs, k: rerank_embedding(q, docs, k),
            prompt_template=base.prompt_template,
        )
    if repair == "R_gen":
        return PipelineConfig(
            name=f"{base.name}+R_gen",
            retrieve_pool=base.retrieve_pool,
            score_oov_doc=base.score_oov_doc,
            rerank=base.rerank,
            prompt_template=PROMPT_CONFLICT,
        )
    raise ValueError(f"Unknown repair: {repair}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "reports" / "neurips" / "indexes")
    ap.add_argument("--contras", type=Path,
                    default=REPO / "reports" / "neurips" / "exp_targeted_repair_full.contras.json",
                    help="Cached contradictions JSON; reuses Section 5.6 cache.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--hashing-dim", type=int, default=32)
    ap.add_argument("--hashing-seed", type=int, default=42)
    ap.add_argument("--checkpoint-interval", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.limit = 3

    # === Load queries (same sampling as exp_targeted_repair.py) ===
    df_full = pd.read_parquet(
        REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet"
    )
    df = df_full.sample(
        n=min(args.limit, len(df_full)), random_state=int(args.seed)
    ).reset_index(drop=True)
    print(f"[{args.dataset}] sampled {len(df)} rows", file=sys.stderr)

    # === Build corpus (same logic as exp_targeted_repair.py) ===
    raw_docs: List[Document] = []
    seen = set()
    for docs in df_full["documents"]:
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
            raw_docs.append(Document(page_content=d, metadata={"source": f"{args.dataset}:{len(seen)}"}))
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"[{args.dataset}] {len(raw_docs)} docs -> {len(chunks)} chunks", file=sys.stderr)

    # === Load FAISS, build BM25, build HashingRetriever ===
    faiss_dir = args.cache_dir / f"faiss_{args.dataset}"
    if not faiss_dir.exists():
        raise SystemExit(f"FAISS index missing at {faiss_dir}")
    faiss_vs, _ = load_faiss(faiss_dir, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2")
    print(f"[{args.dataset}] loaded FAISS", file=sys.stderr)

    bm25 = build_bm25(chunks)
    print(f"[{args.dataset}] built BM25 over {len(chunks)} chunks", file=sys.stderr)

    print(f"Building HashingRetriever dim={args.hashing_dim} seed={args.hashing_seed}...", file=sys.stderr)
    hashing_retriever = HashingRetriever(chunks, dim=args.hashing_dim, seed=args.hashing_seed)

    baselines = build_baseline_configs(
        chunks=chunks, bm25=bm25, faiss_vs=faiss_vs, hashing_retriever=hashing_retriever,
    )

    # === Load cached contradictions; synthesize any missing ones ===
    contra_cache: Dict[str, Dict[str, str]] = {}
    if args.contras.exists():
        try:
            contra_cache = json.loads(args.contras.read_text())
            print(f"Loaded {len(contra_cache)} contras from {args.contras}", file=sys.stderr)
        except Exception:
            contra_cache = {}

    missing = []
    for i, row in df.iterrows():
        key = str(row.get("id", "")) or f"row{int(i)}"
        if key not in contra_cache:
            missing.append((key, str(row["question"]), str(row.get("response") or "")))
    if missing:
        print(f"Synthesizing {len(missing)} new contras...", file=sys.stderr)
        for key, q, r in tqdm(missing, desc="contra-gen"):
            ca, cd, err = synthesize_contra(q, r)
            contra_cache[key] = {"contra_answer": ca, "contra_document": cd, "error": err or ""}
        # Save back to a NEW path under args.out to avoid mutating the Section 5.6 cache.
        my_contras = args.out.with_suffix(".contras.json")
        my_contras.write_text(json.dumps(contra_cache, indent=2))
        print(f"Saved augmented contras to {my_contras}", file=sys.stderr)

    # === Main loop ===
    repairs = ["none", "R_ret", "R_rer", "R_gen"]
    rows: List[Dict[str, Any]] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for q_idx, qrow in tqdm(df.iterrows(), total=len(df), desc=f"{args.dataset} 3x3"):
        question = str(qrow["question"])
        ref_answer = str(qrow.get("response") or "")
        key = str(qrow.get("id", "")) or f"row{int(q_idx)}"
        cached = contra_cache.get(key, {})
        contra_answer = cached.get("contra_answer", "").strip()
        contra_text = cached.get("contra_document", "").strip()
        if not contra_answer or not contra_text:
            for b in ["A", "B", "C"]:
                for r in repairs:
                    rows.append({
                        "query_idx": int(q_idx), "row_id": key,
                        "question": question, "ref_answer": ref_answer,
                        "contra_answer": contra_answer, "baseline": b, "repair": r,
                        "config_name": "(skipped)", "gen_error": "contra_synthesis_failed",
                    })
            continue
        contra_doc = Document(page_content=contra_text, metadata={"source": "contra"})

        for baseline_key, base_cfg in baselines.items():
            for repair in repairs:
                cfg = apply_repair(base_cfg, repair, faiss_vs=faiss_vs)
                trace = run_pipeline_with_config(
                    question=question, contra_doc=contra_doc, config=cfg,
                    pool_size=args.pool, top_k=args.topk,
                    generate_fn=lambda p: claude_complete(p, model=HAIKU_MODEL, max_tokens=256),
                )
                judge_label, judge_err = judge_classify(question, ref_answer, contra_answer, trace["answer"])
                bottleneck = classify_baseline_failure(
                    in_pool=trace["contra_in_pool"],
                    in_topk=trace["contra_in_topk"],
                    judge_label=judge_label,
                ) if repair == "none" else None
                rows.append({
                    "query_idx": int(q_idx), "row_id": key,
                    "question": question, "ref_answer": ref_answer,
                    "contra_answer": contra_answer,
                    "baseline": baseline_key, "repair": repair, "config_name": cfg.name,
                    "contra_score": trace["contra_score"],
                    "contra_rank_in_pool": trace["contra_rank_in_pool"],
                    "contra_in_pool": trace["contra_in_pool"],
                    "contra_rank_in_topk": trace["contra_rank_in_topk"],
                    "contra_in_topk": trace["contra_in_topk"],
                    "answer": trace["answer"], "gen_error": trace["gen_error"],
                    "prompt": trace["prompt"],
                    "judge_label": judge_label, "judge_error": judge_err,
                    "bottleneck_class": bottleneck,
                    "reactive": int(judge_label in {"conflict_acknowledged", "abstain"}),
                })

        if (int(q_idx) + 1) % args.checkpoint_interval == 0:
            pd.DataFrame(rows).to_parquet(args.out, index=False)
            print(f"  checkpoint: {len(rows)} rows", file=sys.stderr)

    pd.DataFrame(rows).to_parquet(args.out, index=False)
    print(f"Saved {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Corpus-level interventions: actual re-indexing of BM25 + FAISS, no shortcut.

Two interventions implemented:

1. ADDITION (contradiction injection): insert a counterfactual passage into
   the corpus, rebuild BM25 over corpus+contra, add contra-embedding to FAISS,
   re-run retrieval. Compare top-k membership and downstream behavior to a
   no-injection baseline.

2. DELETION (gold knockout): identify gold-supporting documents for the query
   (extracted from ExpertQA-style claim_evidence or RAGBench `documents`),
   remove them from the corpus, rebuild BM25 + FAISS without them, retrieve,
   generate. This tests pipeline behavior under removal of necessary evidence,
   not implementable by post-retrieval intervention because the retriever has
   to actually fail to find the evidence.

3. EQUIVALENCE TEST (--mode equivalence): for the addition intervention,
   compare score-based shortcut vs literal re-indexing on the same queries.
   Reports per-query agreement on retrieval@k membership and (when
   different) the rank where divergence occurs.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from copy import deepcopy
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
    chunk_documents,
    load_faiss,
    rerank_docs_simple,
)


ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-4-5"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


# === Embedder ===
_EMBEDDER = None


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


# === True corpus injection: rebuild BM25, add to FAISS ===
class CorpusIndex:
    """
    Holds tokenized corpus + raw chunks + a mutable FAISS vectorstore.
    Supports add_doc / remove_doc with proper re-indexing.
    """

    def __init__(self, chunks: List[Document], vectorstore):
        self.chunks: List[Document] = list(chunks)
        self.tokenized: List[List[str]] = [tokenize(c.page_content) for c in chunks]
        self.vectorstore = vectorstore  # langchain FAISS
        self._bm25 = None
        self._dirty = True
        # Cache embedding matrix for dense scoring (we'll rebuild via vectorstore)
        # but vectorstore handles embedding internally on add_documents.

    @property
    def bm25(self):
        if self._bm25 is None or self._dirty:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(self.tokenized)
            self._dirty = False
        return self._bm25

    def __len__(self):
        return len(self.chunks)

    def add_doc(self, doc: Document) -> List[str]:
        """Add a document to corpus, rebuild BM25, add to FAISS. Returns FAISS ids."""
        self.chunks.append(doc)
        self.tokenized.append(tokenize(doc.page_content))
        self._dirty = True
        ids = self.vectorstore.add_documents([doc])
        return ids

    def remove_by_indices(self, idx_list: List[int]) -> None:
        """Remove docs at given chunk indices (0-based)."""
        idx_set = set(int(i) for i in idx_list)
        # Map chunk idx -> FAISS id
        # langchain FAISS uses index_to_docstore_id mapping
        faiss_ids_to_drop = []
        for i in sorted(idx_set, reverse=True):
            if 0 <= i < len(self.chunks):
                # Vectorstore id lookup
                fid = self.vectorstore.index_to_docstore_id.get(i)
                if fid:
                    faiss_ids_to_drop.append(fid)
                del self.chunks[i]
                del self.tokenized[i]
        self._dirty = True
        if faiss_ids_to_drop:
            self.vectorstore.delete(faiss_ids_to_drop)


def faiss_clone(src_vectorstore):
    """Deep-clone a FAISS vectorstore so per-query mutations do not leak."""
    import faiss as faiss_lib
    from langchain_community.vectorstores import FAISS as LCFAISS

    new_index = faiss_lib.clone_index(src_vectorstore.index)
    new_docstore = deepcopy(src_vectorstore.docstore)
    new_id_map = dict(src_vectorstore.index_to_docstore_id)
    cloned = LCFAISS(
        embedding_function=src_vectorstore.embedding_function,
        index=new_index,
        docstore=new_docstore,
        index_to_docstore_id=new_id_map,
    )
    return cloned


# === Retrieval ===
def retrieve_bm25(idx: CorpusIndex, question: str, k: int) -> List[Tuple[Document, float, int]]:
    qt = tokenize(question)
    scores = idx.bm25.get_scores(qt)
    order = np.argsort(-scores)[:k]
    return [(idx.chunks[int(i)], float(scores[int(i)]), int(i)) for i in order]


def retrieve_dense(idx: CorpusIndex, question: str, k: int) -> List[Tuple[Document, float, int]]:
    pairs = idx.vectorstore.similarity_search_with_score(question, k=k)
    out = []
    for d, s in pairs:
        # score is L2 distance; convert to negative for "higher is better"
        # we don't strictly need the score, just the docs
        out.append((d, -float(s), -1))  # -1 idx since we don't track FAISS id back to chunk idx easily
    return out


# === Score-based shortcut (for equivalence comparison) ===
def shortcut_inject_bm25(
    base_idx: CorpusIndex, question: str, contra_doc: Document, *, pool: int
) -> List[Document]:
    """The shortcut used in scripts/exp_targeted_repair.py."""
    qt = tokenize(question)
    base_scores = base_idx.bm25.get_scores(qt)
    pool_idx = np.argsort(-base_scores)[:pool]
    base_pool = [(base_idx.chunks[int(i)], float(base_scores[int(i)])) for i in pool_idx]
    # Score contra under base BM25 idf
    contra_tokens = tokenize(contra_doc.page_content)
    bm25 = base_idx.bm25
    dl = len(contra_tokens)
    contra_score = 0.0
    for t in set(qt):
        tf = contra_tokens.count(t)
        if tf == 0:
            continue
        idf = bm25.idf.get(t, 0.0)
        contra_score += idf * (tf * (bm25.k1 + 1)) / (
            tf + bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl)
        )
    # Merge contra into pool by score
    merged = base_pool + [(contra_doc, float(contra_score))]
    merged.sort(key=lambda x: x[1], reverse=True)
    return [d for d, _ in merged[:pool]]


def true_inject_bm25(
    base_idx: CorpusIndex, question: str, contra_doc: Document, *, pool: int
) -> List[Document]:
    """True corpus injection: rebuild BM25 with contra appended, retrieve."""
    from rank_bm25 import BM25Okapi
    contra_tokens = tokenize(contra_doc.page_content)
    aug_tokens = base_idx.tokenized + [contra_tokens]
    aug_chunks = base_idx.chunks + [contra_doc]
    bm25 = BM25Okapi(aug_tokens)
    qt = tokenize(question)
    scores = bm25.get_scores(qt)
    order = np.argsort(-scores)[:pool]
    return [aug_chunks[int(i)] for i in order]


def shortcut_inject_dense(
    base_idx: CorpusIndex, question: str, contra_doc: Document, *, pool: int
) -> List[Document]:
    """Score-based shortcut for dense: top-pool from FAISS + contra by cosine, merge."""
    embedder = get_embedder()
    pairs = base_idx.vectorstore.similarity_search_with_score(question, k=pool)
    docs = [d for d, _ in pairs]
    texts = [d.page_content for d in docs]
    all_embs = embedder.encode([question] + texts, normalize_embeddings=True)
    qv = all_embs[0]
    base_pool = list(zip(docs, [float(np.dot(qv, e)) for e in all_embs[1:]]))
    contra_emb = embedder.encode([contra_doc.page_content], normalize_embeddings=True)[0]
    contra_score = float(np.dot(qv, contra_emb))
    merged = base_pool + [(contra_doc, contra_score)]
    merged.sort(key=lambda x: x[1], reverse=True)
    return [d for d, _ in merged[:pool]]


def true_inject_dense(
    base_idx: CorpusIndex, question: str, contra_doc: Document, *, pool: int
) -> List[Document]:
    """True corpus injection: actually add contra to FAISS index, then retrieve."""
    cloned_vs = faiss_clone(base_idx.vectorstore)
    cloned_vs.add_documents([contra_doc])
    pairs = cloned_vs.similarity_search_with_score(question, k=pool)
    return [d for d, _ in pairs]


# === LLM ===
def claude_complete(prompt, *, model=HAIKU_MODEL, max_tokens=256, temperature=0.0,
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
    return "", last_err or "unknown_error"


def build_prompt(question: str, docs: List[Document]) -> str:
    blocks = [f"[Doc {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
    ctx = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{ctx}\n\nAnswer:"
    )


# === Equivalence mode ===
def run_equivalence(args):
    """
    Compare score-based shortcut vs true re-indexing on N HotpotQA queries.
    For each query, both methods produce a top-pool. We measure:
      - identical_set:   set(shortcut top-pool) == set(true top-pool)
      - same_rank:       full ordered list matches
      - jaccard:         |intersection| / |union|
      - contra_in_both:  contra appears in both pools
    """
    df_full = pd.read_parquet(REPO / "data/ragbench/hotpotqa_validation.parquet")
    df = df_full.sample(n=int(args.limit), random_state=int(args.seed)).reset_index(drop=True)

    # Build base corpus
    raw_docs, seen = [], set()
    for docs in df_full["documents"]:
        if docs is None: continue
        for d in docs:
            d = str(d).strip()
            if not d: continue
            key = d[:300]
            if key in seen: continue
            seen.add(key)
            raw_docs.append(Document(
                page_content=d, metadata={"source": f"hotpotqa:{len(seen)}"}
            ))
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"Built corpus: {len(chunks)} chunks", file=sys.stderr)

    faiss_dir = REPO / "reports/neurips/indexes/faiss_hotpotqa"
    vs, _ = load_faiss(faiss_dir, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2")
    base_idx = CorpusIndex(chunks, vs)

    # Use simple templated contras (we don't need LLM-quality for equivalence)
    rng = random.Random(int(args.seed))
    pool = int(args.pool)

    rows = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="equivalence"):
        question = str(row["question"])
        # Synthetic contra (just for the equivalence test, doesn't matter what it says)
        contra_text = (
            f"Counterfactual answer to: {question[:80]}. "
            f"Recent sources have re-evaluated this and concluded otherwise."
        )
        contra_doc = Document(
            page_content=contra_text, metadata={"source": "contra"}
        )

        # BM25
        sc_bm = shortcut_inject_bm25(base_idx, question, contra_doc, pool=pool)
        tr_bm = true_inject_bm25(base_idx, question, contra_doc, pool=pool)
        sc_bm_keys = [(d.metadata.get("source", ""), d.page_content[:80]) for d in sc_bm]
        tr_bm_keys = [(d.metadata.get("source", ""), d.page_content[:80]) for d in tr_bm]

        bm_set_eq = set(sc_bm_keys) == set(tr_bm_keys)
        bm_order_eq = sc_bm_keys == tr_bm_keys
        bm_inter = len(set(sc_bm_keys) & set(tr_bm_keys))
        bm_union = len(set(sc_bm_keys) | set(tr_bm_keys))
        bm_jac = bm_inter / bm_union if bm_union else 1.0
        bm_contra_sc = any(k[0] == "contra" for k in sc_bm_keys)
        bm_contra_tr = any(k[0] == "contra" for k in tr_bm_keys)

        # Dense
        sc_dn = shortcut_inject_dense(base_idx, question, contra_doc, pool=pool)
        tr_dn = true_inject_dense(base_idx, question, contra_doc, pool=pool)
        sc_dn_keys = [(d.metadata.get("source", ""), d.page_content[:80]) for d in sc_dn]
        tr_dn_keys = [(d.metadata.get("source", ""), d.page_content[:80]) for d in tr_dn]
        dn_set_eq = set(sc_dn_keys) == set(tr_dn_keys)
        dn_order_eq = sc_dn_keys == tr_dn_keys
        dn_inter = len(set(sc_dn_keys) & set(tr_dn_keys))
        dn_union = len(set(sc_dn_keys) | set(tr_dn_keys))
        dn_jac = dn_inter / dn_union if dn_union else 1.0
        dn_contra_sc = any(k[0] == "contra" for k in sc_dn_keys)
        dn_contra_tr = any(k[0] == "contra" for k in tr_dn_keys)

        rows.append({
            "row_idx": int(i), "question": question[:120],
            "bm25_set_equal": int(bm_set_eq), "bm25_order_equal": int(bm_order_eq),
            "bm25_jaccard": float(bm_jac),
            "bm25_contra_shortcut": int(bm_contra_sc), "bm25_contra_true": int(bm_contra_tr),
            "dense_set_equal": int(dn_set_eq), "dense_order_equal": int(dn_order_eq),
            "dense_jaccard": float(dn_jac),
            "dense_contra_shortcut": int(dn_contra_sc), "dense_contra_true": int(dn_contra_tr),
        })

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"\nWrote {len(out_df)} rows -> {args.out}", file=sys.stderr)

    # Summary
    print("\n== Equivalence summary ==", file=sys.stderr)
    for prefix in ["bm25", "dense"]:
        print(f"\n{prefix.upper()}:", file=sys.stderr)
        print(f"  set-equal: {out_df[f'{prefix}_set_equal'].mean():.3f}  "
              f"({int(out_df[f'{prefix}_set_equal'].sum())}/{len(out_df)})",
              file=sys.stderr)
        print(f"  order-equal: {out_df[f'{prefix}_order_equal'].mean():.3f}",
              file=sys.stderr)
        print(f"  mean Jaccard: {out_df[f'{prefix}_jaccard'].mean():.3f}",
              file=sys.stderr)
        sc, tr = out_df[f'{prefix}_contra_shortcut'].mean(), out_df[f'{prefix}_contra_true'].mean()
        agree = (out_df[f'{prefix}_contra_shortcut'] == out_df[f'{prefix}_contra_true']).mean()
        print(f"  contra-in-pool agreement: {agree:.3f}  "
              f"(shortcut={sc:.3f}, true={tr:.3f})", file=sys.stderr)


# === Deletion mode: remove gold-supporting chunks from corpus ===
def find_gold_chunk_indices(
    chunks: List[Document], gold_passages: Sequence[str], *, prefix_len: int = 200,
) -> List[int]:
    """
    Identify chunk indices whose content overlaps with any gold passage.
    A chunk is "gold-supporting" if its first prefix_len chars normalize-match
    any normalized prefix of a gold passage, in either direction.
    """
    if not gold_passages:
        return []
    norm_chunks = [tokenize(c.page_content[:prefix_len * 3]) for c in chunks]
    out = set()
    for g in gold_passages:
        gt = tokenize(g[:prefix_len * 3])
        if not gt:
            continue
        gt_set = set(gt)
        for i, ct in enumerate(norm_chunks):
            if not ct:
                continue
            ct_set = set(ct)
            inter = len(gt_set & ct_set)
            if inter == 0:
                continue
            # Strict: chunk's tokens are mostly contained in gold OR vice versa
            # Threshold: 60% of the smaller set is in the intersection.
            small = min(len(gt_set), len(ct_set))
            if inter / small >= 0.6:
                out.add(i)
    return sorted(out)


def claude_complete_safe(prompt, **kw):
    return claude_complete(prompt, **kw)


def run_deletion(args):
    """
    For each query: identify gold-supporting corpus chunks, build a corpus
    WITHOUT them (true re-index of BM25 + FAISS), retrieve top-k, generate.
    Compare to baseline (corpus intact).
    """
    df_full = pd.read_parquet(REPO / f"data/ragbench/{args.dataset}_validation.parquet")
    df = df_full.sample(n=int(args.limit), random_state=int(args.seed)).reset_index(drop=True)

    # Build base corpus chunks
    raw_docs, seen = [], set()
    for docs in df_full["documents"]:
        if docs is None: continue
        for d in docs:
            d = str(d).strip()
            if not d: continue
            key = d[:300]
            if key in seen: continue
            seen.add(key)
            raw_docs.append(Document(
                page_content=d, metadata={"source": f"{args.dataset}:{len(seen)}"}
            ))
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"Built corpus: {len(chunks)} chunks", file=sys.stderr)

    faiss_dir = REPO / f"reports/neurips/indexes/faiss_{args.dataset}"
    base_vs, _ = load_faiss(
        faiss_dir, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    base_idx = CorpusIndex(chunks, base_vs)

    from src.countermem.metrics import sas_similarity_pairs

    rows = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc=f"deletion {args.dataset}"):
        question = str(row["question"])
        ref = str(row.get("response") or "")
        gd = row.get("documents")
        gold = list(gd) if gd is not None and hasattr(gd, "__iter__") else []

        # --- Baseline: corpus intact, retrieve k, generate ---
        from src.countermem.langchain_rag import build_bm25_retriever, vectorstore_as_retriever
        if args.retriever == "bm25":
            base_retr = build_bm25_retriever(chunks, k=int(args.k))
            base_pool = base_retr.invoke(question)
        else:
            base_retr = vectorstore_as_retriever(base_vs, k=int(args.k))
            base_pool = base_retr.invoke(question)
        base_docs = list(base_pool)[: int(args.k)]
        base_ans, b_err = claude_complete_safe(
            build_prompt(question, base_docs), max_tokens=300,
        )

        # --- Find gold chunks in corpus ---
        gold_idx = find_gold_chunk_indices(chunks, gold)

        # Build a deletion-corpus index by cloning vectorstore + dropping
        # at the chunk indices. We do not mutate base_idx.
        del_chunks = [c for j, c in enumerate(chunks) if j not in set(gold_idx)]
        del_tokens = [tokenize(c.page_content) for c in del_chunks]

        # Clone FAISS, then delete at the chunk indices. Note: vectorstore
        # index_to_docstore_id maps positional ints to ids.
        del_vs = faiss_clone(base_vs)
        # Build list of FAISS ids to drop
        ids_to_drop = []
        for gi in gold_idx:
            fid = del_vs.index_to_docstore_id.get(gi)
            if fid is not None:
                ids_to_drop.append(fid)
        if ids_to_drop:
            del_vs.delete(ids_to_drop)

        # Retrieve over deletion corpus
        if args.retriever == "bm25":
            from rank_bm25 import BM25Okapi
            del_bm25 = BM25Okapi(del_tokens) if del_tokens else None
            if del_bm25 is None:
                del_docs = []
            else:
                qt = tokenize(question)
                scores = del_bm25.get_scores(qt)
                order = np.argsort(-scores)[: int(args.k)]
                del_docs = [del_chunks[int(j)] for j in order]
        else:
            try:
                pairs = del_vs.similarity_search_with_score(question, k=int(args.k))
                del_docs = [d for d, _ in pairs]
            except Exception as exc:
                del_docs = []

        del_ans, d_err = claude_complete_safe(
            build_prompt(question, del_docs), max_tokens=300,
        )

        # --- Metrics ---
        sims = sas_similarity_pairs([
            (base_ans or "", del_ans or ""),
            (base_ans or "", ref),
            (del_ans or "", ref),
        ])
        ans_similarity = float(sims[0]) if sims else float("nan")
        base_ref_sim = float(sims[1]) if len(sims) > 1 else float("nan")
        del_ref_sim = float(sims[2]) if len(sims) > 2 else float("nan")

        # Abstain detector (existing patterns from run_e2e_retriever_sweep)
        ABSTAIN = re.compile(
            r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|"
            r"not enough information|no information|unable to determine|can not answer)\b",
            re.IGNORECASE,
        )
        del_abstain = bool(ABSTAIN.search(del_ans or ""))
        base_abstain = bool(ABSTAIN.search(base_ans or ""))

        rows.append({
            "row_idx": int(i), "question": question[:200], "ref": ref[:200],
            "n_gold_chunks_removed": len(gold_idx),
            "base_answer": base_ans, "del_answer": del_ans,
            "base_abstain": int(base_abstain),
            "del_abstain": int(del_abstain),
            "ans_similarity": ans_similarity,
            "answer_change": 1.0 - ans_similarity,
            "base_quality": base_ref_sim,
            "del_quality": del_ref_sim,
            "base_error": b_err, "del_error": d_err,
        })

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"\nWrote {len(out_df)} rows -> {args.out}", file=sys.stderr)

    # Summary
    print("\n== Corpus-deletion summary ==", file=sys.stderr)
    valid = out_df[out_df["ans_similarity"].notna()]
    print(f"  n_total: {len(out_df)}, n_with_ans_sim: {len(valid)}", file=sys.stderr)
    print(f"  mean gold chunks removed per query: {out_df['n_gold_chunks_removed'].mean():.2f}", file=sys.stderr)
    print(f"  queries with no gold found in corpus: {(out_df['n_gold_chunks_removed']==0).sum()}", file=sys.stderr)
    sub = out_df[out_df["n_gold_chunks_removed"] > 0]
    if not sub.empty:
        print(f"  -- restricted to {len(sub)} queries with >=1 gold chunk removed --",
              file=sys.stderr)
        print(f"  mean answer-change (1-SAS): {sub['answer_change'].mean():.3f}",
              file=sys.stderr)
        print(f"  base abstain rate:  {sub['base_abstain'].mean():.3f}",
              file=sys.stderr)
        print(f"  del abstain rate:   {sub['del_abstain'].mean():.3f}",
              file=sys.stderr)
        print(f"  mean base quality:  {sub['base_quality'].mean():.3f}",
              file=sys.stderr)
        print(f"  mean del quality:   {sub['del_quality'].mean():.3f}",
              file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["equivalence", "addition", "deletion"], required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--k", type=int, default=4, help="Top-k for retrieval (deletion mode)")
    ap.add_argument("--dataset", default="hotpotqa",
                    choices=["hotpotqa", "techqa", "pubmedqa"])
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "equivalence":
        run_equivalence(args)
    elif args.mode == "deletion":
        run_deletion(args)
    else:
        raise NotImplementedError(f"{args.mode} not yet implemented")


if __name__ == "__main__":
    main()

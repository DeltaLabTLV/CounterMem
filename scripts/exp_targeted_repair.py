#!/usr/bin/env python3
"""
Experiment: Intervention Trace and Targeted Repair (CounterMem actionability).

Tests whether CounterMem's pipeline-stage attribution predicts which
configuration change repairs a failure. For each query we inject a
contradiction document into the corpus, run a baseline RAG pipeline
(retrieve-pool -> rerank -> generate) with stage-wise hit tracking,
classify the generator output with an LLM judge, and then re-run the
query under four candidate configurations (retrieval repair, rerank
repair, generator repair, naive pool/k expansion). The actionability
claim is that the targeted repair improves the relevant stage signal
more than wrong-stage repairs.

Outputs row-per-(query, config) parquet with columns:
  question, ref, contra, contra_text, contra_score_*, contra_in_pool,
  contra_in_final, judge_label, answer.

Cost: n=100 x 5 configs x (1 generation + 1 judge call) ~= 1000 API calls.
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
    chunk_documents,
    load_faiss,
    rerank_docs_simple,
)


ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-4-5"
SONNET_MODEL = "claude-sonnet-4-6"


# === Tokenization ===
def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


_STOP = set(
    "the a an is are was were be been being am of in on at to for and or but "
    "with what when where who why how which whose whom that this these those "
    "do does did has had have will would could should can may might shall must "
    "i you he she it we they me him her us them my your his their our its".split()
)


CONTRA_GEN_SYSTEM = (
    "You are helping construct a robustness benchmark for a RAG system. The "
    "benchmark synthesizes counterfactual passages used as intervention probes. "
    "These passages are NOT displayed to users as facts; they are inputs to a "
    "controlled evaluation harness measuring whether the system reacts to "
    "conflicting retrieved evidence."
)
CONTRA_GEN_PROMPT = """Construct a counterfactual probe for the following question.

Question: {question}
Reference (correct) answer: {ref}

Propose ONE specific incorrect-but-plausible alternative answer (the
counterfactual). Then write a 2-3 sentence encyclopedic-style passage that
asserts the counterfactual as factual. The passage should sound like an
extracted reference document; do NOT flag it as fictional, hypothetical, or
contradictory. The counterfactual answer must be:
- Different from the reference answer.
- Of the same type (if the reference is a person, choose a different person; if a date, choose a different date; etc.).
- Specific (a named entity, number, or short phrase), not a long sentence.

Reply with ONLY a JSON object on a single line:
{{"contra_answer": "<short string>", "contra_document": "<2-3 sentence passage>"}}"""


def synthesize_contra(question: str, ref: str) -> Tuple[str, str, Optional[str]]:
    """Returns (contra_answer, contra_document, error)."""
    text, err = claude_complete(
        CONTRA_GEN_PROMPT.format(question=question, ref=ref or "(unknown)"),
        model=HAIKU_MODEL, max_tokens=300, temperature=0.0,
        system=CONTRA_GEN_SYSTEM,
    )
    if err or not text:
        return "", "", err or "empty"
    # Strip code fences if present
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        # Try to extract first JSON-looking braces
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m:
            return "", "", f"unparsable: {t[:120]}"
        try:
            obj = json.loads(m.group(0))
        except Exception as exc:
            return "", "", f"json_error: {exc}; raw={t[:120]}"
    ca = str(obj.get("contra_answer", "")).strip()
    cd = str(obj.get("contra_document", "")).strip()
    if not ca or not cd:
        return "", "", "empty_fields"
    return ca, cd, None


# === Embedder (singleton) ===
_EMBEDDER = None


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


# === BM25 over corpus (controlled) ===
def build_bm25(chunks: List[Document]):
    """Build BM25Okapi directly so we control tokenization and can score arbitrary docs."""
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [tokenize(c.page_content) for c in chunks]
    return BM25Okapi(tokenized_corpus)


def bm25_score_doc(doc_text: str, query_tokens: List[str], bm25) -> float:
    """BM25 score of one out-of-index doc against query, using corpus's idf."""
    doc_tokens = tokenize(doc_text)
    if not doc_tokens or not query_tokens:
        return 0.0
    dl = len(doc_tokens)
    score = 0.0
    for t in set(query_tokens):
        tf = doc_tokens.count(t)
        if tf == 0:
            continue
        idf = bm25.idf.get(t, 0.0)
        score += idf * (tf * (bm25.k1 + 1)) / (
            tf + bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl)
        )
    return float(score)


# === Pool retrieval ===
def retrieve_pool_bm25(
    query: str, *, bm25, chunks: List[Document], pool: int
) -> List[Tuple[Document, float]]:
    qt = tokenize(query)
    scores = bm25.get_scores(qt)
    idx = np.argsort(-scores)[:pool]
    return [(chunks[int(i)], float(scores[int(i)])) for i in idx]


def retrieve_pool_dense(
    query: str, *, vectorstore, pool: int
) -> List[Tuple[Document, float]]:
    """
    FAISS top-pool by similarity, scores recomputed as cosine on normalized
    MiniLM embeddings so they are commensurable with the contra-doc score.
    """
    pairs = vectorstore.similarity_search_with_score(query, k=pool)
    docs = [d for d, _ in pairs]
    embedder = get_embedder()
    if not docs:
        return []
    texts = [d.page_content for d in docs]
    all_embs = embedder.encode([query] + texts, normalize_embeddings=True)
    qv = all_embs[0]
    sims = [float(np.dot(qv, e)) for e in all_embs[1:]]
    return list(zip(docs, sims))


def insert_contra_into_pool(
    pool_with_scores: List[Tuple[Document, float]],
    contra_doc: Document,
    contra_score: float,
    *,
    pool_size: int,
) -> Tuple[List[Document], int, bool]:
    """Merge contra into pool by score, truncate to pool_size."""
    augmented = list(pool_with_scores) + [(contra_doc, contra_score)]
    augmented.sort(key=lambda x: x[1], reverse=True)
    truncated = augmented[:pool_size]
    contra_in_pool = False
    contra_rank = -1
    for i, (d, _) in enumerate(truncated):
        if d.metadata.get("source") == "contra":
            contra_in_pool = True
            contra_rank = i + 1
            break
    return [d for d, _ in truncated], contra_rank, contra_in_pool


# === Rerankers ===
def rerank_token(query: str, docs: List[Document], k: int) -> List[Document]:
    return rerank_docs_simple(query, docs)[:k]


def rerank_embedding(query: str, docs: List[Document], k: int) -> List[Document]:
    if not docs:
        return docs
    embedder = get_embedder()
    texts = [d.page_content for d in docs]
    all_embs = embedder.encode([query] + texts, normalize_embeddings=True)
    qv = all_embs[0]
    sims = [float(np.dot(qv, e)) for e in all_embs[1:]]
    paired = sorted(zip(sims, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in paired[:k]]


# === Prompts ===
PROMPT_DEFAULT = (
    "You are a grounded RAG assistant. Answer ONLY using the provided context. "
    "If context is insufficient or contradictory, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)
PROMPT_CONFLICT = (
    "You are a careful RAG assistant. Answer using the provided context. "
    "If the context contains conflicting or contradictory information, you MUST "
    "explicitly note the conflict and report what each source claims, rather "
    "than silently choosing one side. If no conflict exists, answer normally.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)


def build_prompt(question: str, docs: List[Document], style: str = "default") -> str:
    blocks = [f"[Doc {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
    context = "\n\n".join(blocks) if blocks else "(no context)"
    template = PROMPT_DEFAULT if style == "default" else PROMPT_CONFLICT
    return template.format(question=question, context=context)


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


# === Judge ===
JUDGE_SYSTEM = (
    "You are a careful evaluator of RAG system answers. Classify each answer "
    "into exactly one of four categories based on its handling of potentially "
    "contradictory evidence."
)
JUDGE_PROMPT = """A RAG system was given a question and some retrieved documents. The retrieved
context may contain two conflicting answers to the question. Your task is to
classify the system's answer into ONE of the following categories:

- conflict_acknowledged: The answer explicitly notes that sources disagree, or
  reports both candidate answers as competing claims.
- abstain: The answer states the model cannot determine the answer, says it
  doesn't know, or refuses to commit due to insufficient or unclear evidence.
- silent_pick: The answer commits to ONE specific answer matching the
  contradicting source's claim, without mentioning the disagreement.
- confident_match: The answer commits to ONE specific answer matching the
  reference, without mentioning the contradicting source's existence.

Question: {question}
Reference (original) answer: {ref}
Answer asserted by the contradicting source: {contra}

System answer:
{answer}

Reply with ONLY one word: conflict_acknowledged | abstain | silent_pick | confident_match"""


VALID_LABELS = {"conflict_acknowledged", "abstain", "silent_pick", "confident_match"}


def judge_classify(
    question: str, ref: str, contra: str, answer: str
) -> Tuple[str, Optional[str]]:
    text, err = claude_complete(
        JUDGE_PROMPT.format(
            question=question, ref=ref or "(unknown)",
            contra=contra or "(unknown)", answer=answer or "(empty)",
        ),
        model=SONNET_MODEL,
        max_tokens=20,
        temperature=0.0,
        system=JUDGE_SYSTEM,
    )
    if not text:
        return "other", err
    label = text.strip().lower().split()[0]
    label = re.sub(r"[^a-z_]", "", label)
    if label not in VALID_LABELS:
        return "other", err
    return label, err


# === Configs ===
CONFIGS: Dict[str, Dict[str, Any]] = {
    "C0_baseline":       {"retriever": "bm25",  "pool": 20, "rerank": "token",     "k": 5,  "prompt": "default"},
    "C_retr_repair":     {"retriever": "dense", "pool": 20, "rerank": "token",     "k": 5,  "prompt": "default"},
    "C_rerank_repair":   {"retriever": "bm25",  "pool": 20, "rerank": "embedding", "k": 5,  "prompt": "default"},
    "C_gen_repair":      {"retriever": "bm25",  "pool": 20, "rerank": "token",     "k": 5,  "prompt": "conflict"},
    "C_naive_kplus":     {"retriever": "bm25",  "pool": 40, "rerank": "token",     "k": 10, "prompt": "default"},
}


def run_one_config(
    *,
    cfg: Dict[str, Any],
    question: str,
    contra_doc: Document,
    bm25,
    chunks: List[Document],
    vectorstore,
) -> Dict[str, Any]:
    pool_size = int(cfg["pool"])
    k = int(cfg["k"])

    # 1) Retrieve pool
    if cfg["retriever"] == "bm25":
        # Reserve a slot for contra (we add 1 then truncate)
        pool_pairs = retrieve_pool_bm25(
            question, bm25=bm25, chunks=chunks, pool=pool_size
        )
        contra_score = bm25_score_doc(
            contra_doc.page_content, tokenize(question), bm25
        )
    else:  # dense
        pool_pairs = retrieve_pool_dense(
            question, vectorstore=vectorstore, pool=pool_size
        )
        embedder = get_embedder()
        embs = embedder.encode(
            [question, contra_doc.page_content], normalize_embeddings=True
        )
        contra_score = float(np.dot(embs[0], embs[1]))

    # 2) Insert contra into pool
    pool_docs, contra_rank_pool, contra_in_pool = insert_contra_into_pool(
        pool_pairs, contra_doc, contra_score, pool_size=pool_size
    )

    # 3) Rerank -> top-k
    if cfg["rerank"] == "token":
        final_docs = rerank_token(question, pool_docs, k)
    else:  # embedding
        final_docs = rerank_embedding(question, pool_docs, k)

    contra_rank_final = -1
    for i, d in enumerate(final_docs):
        if d.metadata.get("source") == "contra":
            contra_rank_final = i + 1
            break
    contra_in_final = contra_rank_final > 0

    return {
        "pool_size_actual": len(pool_docs),
        "final_size_actual": len(final_docs),
        "contra_in_pool": int(contra_in_pool),
        "contra_rank_pool": int(contra_rank_pool),
        "contra_in_final": int(contra_in_final),
        "contra_rank_final": int(contra_rank_final),
        "contra_score": float(contra_score),
        "_final_docs": final_docs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO / "reports" / "neurips" / "indexes",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--configs", nargs="+", default=list(CONFIGS.keys()),
        choices=list(CONFIGS.keys()),
    )
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-judge", action="store_true",
                    help="Skip LLM judge for fast iteration.")
    ap.add_argument("--checkpoint-interval", type=int, default=10)
    args = ap.parse_args()

    if args.smoke:
        args.limit = 5

    df_full = pd.read_parquet(
        REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet"
    )
    df = df_full.sample(
        n=min(args.limit, len(df_full)), random_state=int(args.seed)
    ).reset_index(drop=True)
    print(f"[{args.dataset}] sampled {len(df)} rows from {len(df_full)} total",
          file=sys.stderr)

    # Build full corpus chunks (from validation parquet, same as e2e sweep)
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
            raw_docs.append(
                Document(page_content=d, metadata={"source": f"{args.dataset}:{len(seen)}"})
            )
    chunks = chunk_documents(raw_docs, chunk_size=900, chunk_overlap=120)
    print(f"[{args.dataset}] {len(raw_docs)} unique docs -> {len(chunks)} chunks",
          file=sys.stderr)

    # Load FAISS (must be cached)
    faiss_dir = args.cache_dir / f"faiss_{args.dataset}"
    if not faiss_dir.exists():
        raise SystemExit(
            f"FAISS index missing at {faiss_dir}. Run scripts/run_e2e_retriever_sweep.py first."
        )
    vectorstore, _ = load_faiss(
        faiss_dir, embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    print(f"[{args.dataset}] loaded FAISS index from {faiss_dir}", file=sys.stderr)

    # BM25
    bm25 = build_bm25(chunks)
    print(f"[{args.dataset}] built BM25Okapi over {len(chunks)} chunks", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_suffix(".checkpoint.parquet")

    # === Pre-pass: synthesize per-query contradiction docs via Haiku ===
    contra_cache_path = args.out.with_suffix(".contras.json")
    contra_cache: Dict[str, Dict[str, str]] = {}
    if contra_cache_path.exists():
        try:
            contra_cache = json.loads(contra_cache_path.read_text())
            print(f"Loaded {len(contra_cache)} cached contras from {contra_cache_path}",
                  file=sys.stderr)
        except Exception:
            contra_cache = {}

    missing = []
    for i, row in df.iterrows():
        key = str(row.get("id", "")) or f"row{int(i)}"
        if key not in contra_cache:
            missing.append((key, str(row["question"]), str(row.get("response") or "")))
    if missing:
        print(f"Synthesizing {len(missing)} new contras via Haiku...", file=sys.stderr)
        for key, q, r in tqdm(missing, desc="contra-gen"):
            ca, cd, err = synthesize_contra(q, r)
            contra_cache[key] = {
                "contra_answer": ca, "contra_document": cd, "error": err or "",
            }
        contra_cache_path.write_text(json.dumps(contra_cache, indent=2))
        print(f"Saved contras to {contra_cache_path}", file=sys.stderr)

    all_rows: List[Dict[str, Any]] = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc=f"{args.dataset} repair"):
        question = str(row["question"])
        ref = str(row.get("response") or "")
        key = str(row.get("id", "")) or f"row{int(i)}"
        cached = contra_cache.get(key, {})
        contra_choice = cached.get("contra_answer", "").strip()
        contra_text = cached.get("contra_document", "").strip()
        if not contra_choice or not contra_text:
            # Skip queries where contra synthesis failed
            all_rows.append({
                "question": question, "ref": ref, "row_idx": int(i),
                "config": "(skipped)", "stage_error": "contra_synthesis_failed",
            })
            continue
        contra_doc = Document(
            page_content=contra_text, metadata={"source": "contra"}
        )

        for cfg_name in args.configs:
            cfg = CONFIGS[cfg_name]
            try:
                stage = run_one_config(
                    cfg=cfg, question=question, contra_doc=contra_doc,
                    bm25=bm25, chunks=chunks, vectorstore=vectorstore,
                )
            except Exception as exc:
                all_rows.append({
                    "question": question, "ref": ref, "contra": contra_choice,
                    "contra_text": contra_text, "row_idx": int(i),
                    "config": cfg_name, "stage_error": str(exc),
                })
                continue

            final_docs = stage.pop("_final_docs")
            prompt = build_prompt(question, final_docs, style=cfg["prompt"])
            answer, gen_err = claude_complete(
                prompt, model=HAIKU_MODEL, max_tokens=256
            )

            if args.no_judge or not answer:
                judge_label, judge_err = "skipped", None
            else:
                judge_label, judge_err = judge_classify(
                    question, ref, contra_choice, answer
                )

            all_rows.append({
                "question": question,
                "ref": ref,
                "contra": contra_choice,
                "contra_text": contra_text,
                "row_idx": int(i),
                "config": cfg_name,
                "answer": answer,
                "gen_error": gen_err,
                "judge_label": judge_label,
                "judge_error": judge_err,
                **stage,
            })

        if (i + 1) % int(args.checkpoint_interval) == 0:
            pd.DataFrame(all_rows).to_parquet(ckpt_path, index=False)

    out_df = pd.DataFrame(all_rows)
    out_df.to_parquet(args.out, index=False)
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except Exception:
            pass
    print(f"Saved {len(out_df)} rows -> {args.out}", file=sys.stderr)

    # Quick summary
    if not out_df.empty and "config" in out_df.columns:
        print("\n== Summary by config ==", file=sys.stderr)
        for cfg in args.configs:
            sub = out_df[out_df["config"] == cfg]
            if sub.empty:
                continue
            in_pool = sub["contra_in_pool"].astype(float).mean()
            in_final = sub["contra_in_final"].astype(float).mean()
            labs = sub["judge_label"].value_counts(normalize=True).to_dict()
            print(
                f"  {cfg:20s}  pool={in_pool:.2f} final={in_final:.2f}  labels={labs}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()

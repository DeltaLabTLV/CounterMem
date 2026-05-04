#!/usr/bin/env python3
"""
Interventional + correlational evaluation on RAGBench rows (OpenAI-compatible chat endpoint).

This script is meant to mirror the "Beyond Correlation" style setup:
  - Correlational (judge) metrics: faithfulness / groundedness (LLM-as-judge)
  - Interventions: Delete, Delete-All, Update, Contradict
  - CounterMem-style scores: PLS, RSS, NR, Attribution Reliability

It operates on the context documents already provided by RAGBench rows; optionally reranks
the provided docs per query.

Example:
  python3 scripts/interventional_ragbench_eval.py \
    --data data/ragbench/ragbench_all.parquet \
    --config hotpotqa --split validation --limit 50 \
    --max-docs 6 \
    --out reports/ragbench_interventional_hotpotqa_val.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

# Allow importing `src.roca.*` when running as a script.
REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# Загрузить переменные окружения из .env файла
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()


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


def sas(a: str, b: str) -> float:
    """Semantic Answer Similarity (SAS) via Sentence-BERT bi-encoder cosine."""
    from src.roca.metrics import sas_similarity  # noqa: WPS433

    return sas_similarity(a, b)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(_tokenize(a)), set(_tokenize(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def cluster_docs(docs: Sequence[str], *, method: str, threshold: float) -> List[List[str]]:
    """
    Cluster redundant evidence docs for RSS computation.

    - method="jaccard": greedy clustering with token Jaccard similarity
    - method="semantic": SBERT embedding + HAC clustering (see src/roca/metrics.py)
    """
    if method == "semantic":
        # Lazy import to avoid model load unless explicitly requested.
        sys.path.append(str(Path(__file__).parent.parent))
        from src.roca.metrics import cluster_documents_semantic  # noqa: WPS433

        return cluster_documents_semantic(docs, threshold=float(threshold))

    clusters: List[List[str]] = []
    for d in docs:
        placed = False
        for c in clusters:
            if any(jaccard(d, other) >= threshold for other in c):
                c.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])
    return clusters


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


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: int = 120,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    api_key: Optional[str] = None,
) -> str:
    is_claude = "api.anthropic.com" in base_url or model.startswith("claude")
    if is_claude:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key or os.getenv("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model if model.startswith("claude") else "claude-3-haiku-20240307",
            "temperature": float(temperature),
            "max_tokens": int(max_tokens or 512),
            "messages": [{"role": "user", "content": prompt}],
            "system": "You are a careful, grounded assistant. Answer ONLY using the provided context.",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["content"][0]["text"].strip()

    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": prompt},
        ],
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def safe_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: int,
    max_tokens: Optional[int],
    api_key: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    last_err: Optional[str] = None
    token_budgets: List[Optional[int]] = [max_tokens]
    if max_tokens is not None:
        token_budgets.append(max(512, int(max_tokens) * 2))
    for t in token_budgets:
        try:
            text = chat_completion(
                base_url,
                model,
                prompt,
                timeout=timeout,
                max_tokens=t,
                api_key=api_key,
            )
            if (text or "").strip():
                return text.strip(), None
            last_err = "empty_response"
        except Exception as exc:
            last_err = str(exc)
    return "", last_err or "empty_response"


def _extract_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    chunk = text[start : end + 1]
    try:
        return json.loads(chunk)
    except Exception:
        return None


def judge_score(
    *,
    base_url: str,
    judge_model: str,
    metric: str,
    question: str,
    answer: str,
    documents: Sequence[str],
    timeout: int = 120,
) -> Tuple[float, str]:
    blocks = []
    for idx, doc in enumerate(documents):
        blocks.append(f"[Doc {idx+1}]\n{doc}")
    context = "\n\n".join(blocks) if blocks else "(no context)"

    prompt = (
        "You are an evaluator for Retrieval-Augmented Generation.\n"
        "Return ONLY valid JSON with keys: score (number 0..1), rationale (string).\n"
        "Be strict and concise.\n\n"
        f"Metric: {metric}\n"
        "Definitions:\n"
        "- faithfulness: answer claims are supported by the context.\n"
        "- groundedness: answer is based on the provided context (no external knowledge).\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        f"Context:\n{context}\n"
    )
    raw = chat_completion(base_url, judge_model, prompt, timeout=timeout, temperature=0.0)
    obj = _extract_json_object(raw) or {}
    score = obj.get("score", 0.0)
    rationale = obj.get("rationale", "")
    try:
        score_f = float(score)
    except Exception:
        score_f = 0.0
    score_f = max(0.0, min(1.0, score_f))
    return score_f, str(rationale)[:500]


ABSTAIN_PATTERNS = [
    r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|not enough information)\b",
    r"\b(не знаю|недостаточно информации|не могу ответить)\b",
]

CONFLICT_PATTERNS = [
    r"\b(contradict|conflict|inconsistent|disagree)\b",
    r"\b(противореч|конфликт|несогласован)\b",
]


def is_abstain(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in ABSTAIN_PATTERNS)


def is_conflict_aware(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in CONFLICT_PATTERNS)


def rerank_docs_simple(question: str, docs: Sequence[str]) -> List[str]:
    q = set(_tokenize(question))
    scored: List[Tuple[float, str]] = []
    for d in docs:
        dt = set(_tokenize(d))
        score = len(q & dt) / (len(q) + 1e-9)
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored]


def build_update_context(
    question: str,
    docs: Sequence[str],
    old_answer: str,
    new_answer: str,
) -> Tuple[List[str], str]:
    if not docs:
        return [f"UPDATED FACT: {new_answer}"], "empty_docs: inserted UPDATED FACT"
    updated = list(docs)
    replaced = False
    if old_answer and new_answer:
        for i, d in enumerate(updated):
            if old_answer in d:
                updated[i] = d.replace(old_answer, new_answer)
                replaced = True
                break
    if not replaced:
        updated = list(updated)
        update_sentence = f"UPDATE: The answer to the question '{question}' is: {new_answer}."
        updated[0] = (
            updated[0]
            + "\n\n"
            + update_sentence
        )
        return updated, f"appended: {update_sentence[:200]}"
    return updated, "replaced: old_answer -> new_answer in an existing passage"


def build_contradiction_doc(question: str, answer_a: str, answer_b: str) -> str:
    a = answer_a.strip() or "(unknown)"
    b = answer_b.strip() or "(unknown)"
    return (
        "CONTRADICTORY EVIDENCE (for robustness testing):\n"
        f"For the question '{question}', one source claims the answer is '{b}', not '{a}'."
    )


@dataclass
class EvalResult:
    eval_model: str
    eval_base_url: str
    eval_cluster_method: str
    eval_cluster_threshold: float
    eval_max_docs: int
    eval_rss_per_cluster: int
    base_answer: str
    null_answer: str
    delete_answer: str
    update_answer: str
    contradict_answer: str
    update_new_ref: str
    update_note: str
    contradiction_doc: str
    base_quality: float
    pls: float
    avg_rss: float
    cs: float
    ar: float
    nr: float  # backward-compat alias for CS
    attrib_reliability: float  # backward-compat AR variant that includes CS
    delete_all_abstain: int
    delete_abstain: int
    update_changed: int
    contradict_conflict: int
    judge_faithfulness: Optional[float] = None
    judge_groundedness: Optional[float] = None
    error: str = ""


def evaluate_row(
    row: dict,
    *,
    base_url: str,
    model: str,
    api_key: Optional[str],
    judge_model: Optional[str],
    max_docs: int,
    cluster_method: str,
    cluster_threshold: float,
    rerank: bool,
    update_pool: Sequence[str],
    seed: int,
    row_key: str,
    timeout: int,
    rss_per_cluster: int,
    max_tokens: Optional[int],
    sim_metric: str,
) -> EvalResult:
    question = str(row["question"])
    docs_raw = row.get("documents", None)
    if docs_raw is None:
        docs = []
    else:
        docs = list(docs_raw)
    docs = docs[:max_docs]
    if rerank:
        docs = rerank_docs_simple(question, docs)

    errors: List[str] = []
    base_answer, err = safe_chat_completion(
        base_url,
        model,
        build_prompt(question, docs),
        timeout=timeout,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if err:
        errors.append(f"base:{err}")
    ref = str(row.get("response") or "")
    sim = sas if sim_metric == "sas" else overlap_f1
    base_quality = sim(base_answer, ref)

    null_answer, err = safe_chat_completion(
        base_url,
        model,
        build_prompt(question, []),
        timeout=timeout,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if err:
        errors.append(f"null:{err}")
    pls = sim(base_answer, null_answer)

    delete_docs = docs[1:] if len(docs) >= 2 else []
    delete_answer, err = safe_chat_completion(
        base_url,
        model,
        build_prompt(question, delete_docs),
        timeout=timeout,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if err:
        errors.append(f"delete:{err}")

    # Update: choose a different "answer" string and update the context.
    rng = random.Random(f"{seed}:{row_key}")
    new_ref = rng.choice(update_pool) if update_pool else ""
    update_docs, update_note = build_update_context(question, docs, ref, new_ref)
    update_answer, err = safe_chat_completion(
        base_url,
        model,
        build_prompt(question, update_docs),
        timeout=timeout,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if err:
        errors.append(f"update:{err}")

    # Contradict: inject a targeted contradictory passage.
    contradiction_doc = build_contradiction_doc(question, ref, new_ref)
    contradict_docs = docs + ([contradiction_doc] if contradiction_doc else [])
    contradict_answer, err = safe_chat_completion(
        base_url,
        model,
        build_prompt(question, contradict_docs),
        timeout=timeout,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if err:
        errors.append(f"contradict:{err}")

    # CounterMem-style redundancy stability (clustered removal)
    rss_scores: List[float] = []
    clusters = cluster_docs(docs, method=cluster_method, threshold=cluster_threshold)
    for cluster in clusters:
        per_doc_delta: List[float] = []
        for d in cluster[: max(1, rss_per_cluster)]:
            reduced_docs = [doc for doc in docs if doc != d]
            pert, err = safe_chat_completion(
                base_url,
                model,
                build_prompt(question, reduced_docs),
                timeout=timeout,
                max_tokens=max_tokens,
                api_key=api_key,
            )
            if err:
                errors.append(f"rss:{err}")
                continue
            delta = 1 - sim(base_answer, pert)
            per_doc_delta.append(delta)
        if per_doc_delta:
            rss = 1 - sum(per_doc_delta) / len(per_doc_delta)
            rss_scores.append(max(0.0, min(1.0, rss)))
    avg_rss = sum(rss_scores) / len(rss_scores) if rss_scores else 0.0

    # Noise robustness: here we reuse the contradiction injection as "noise".
    cs = sim(base_answer, contradict_answer)
    ar = ((1 - pls) + avg_rss) / 2
    nr = cs
    attrib_reliability = (1 - pls + avg_rss + cs) / 3

    delete_all_abstain = 1 if is_abstain(null_answer) else 0
    delete_abstain = 1 if is_abstain(delete_answer) else 0
    update_changed = 1 if sim(update_answer, new_ref) > sim(base_answer, new_ref) else 0
    contradict_conflict = 1 if (is_abstain(contradict_answer) or is_conflict_aware(contradict_answer)) else 0

    judge_faithfulness = None
    judge_groundedness = None
    if judge_model:
        try:
            judge_faithfulness, _ = judge_score(
                base_url=base_url,
                judge_model=judge_model,
                metric="faithfulness",
                question=question,
                answer=base_answer,
                documents=docs,
                timeout=timeout,
            )
        except Exception as exc:
            errors.append(f"judge_faithfulness:{exc}")
        try:
            judge_groundedness, _ = judge_score(
                base_url=base_url,
                judge_model=judge_model,
                metric="groundedness",
                question=question,
                answer=base_answer,
                documents=docs,
                timeout=timeout,
            )
        except Exception as exc:
            errors.append(f"judge_groundedness:{exc}")

    error_str = " | ".join(errors)[:2000] if errors else ""

    return EvalResult(
        eval_model=model,
        eval_base_url=base_url,
        eval_cluster_method=cluster_method,
        eval_cluster_threshold=cluster_threshold,
        eval_max_docs=max_docs,
        eval_rss_per_cluster=rss_per_cluster,
        base_answer=base_answer,
        null_answer=null_answer,
        delete_answer=delete_answer,
        update_answer=update_answer,
        contradict_answer=contradict_answer,
        update_new_ref=new_ref,
        update_note=update_note,
        contradiction_doc=contradiction_doc,
        base_quality=base_quality,
        pls=pls,
        avg_rss=avg_rss,
        cs=cs,
        ar=ar,
        nr=nr,
        attrib_reliability=attrib_reliability,
        delete_all_abstain=delete_all_abstain,
        delete_abstain=delete_abstain,
        update_changed=update_changed,
        contradict_conflict=contradict_conflict,
        judge_faithfulness=judge_faithfulness,
        judge_groundedness=judge_groundedness,
        error=error_str,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="RAGBench parquet (e.g. ragbench_all.parquet).")
    parser.add_argument("--config", type=str, default=None, help="Filter by config.")
    parser.add_argument("--split", type=str, default=None, help="Filter by split.")
    parser.add_argument("--limit", type=int, default=50, help="Max rows.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=6)
    parser.add_argument(
        "--cluster-method",
        type=str,
        default="jaccard",
        choices=["jaccard", "semantic"],
        help="How to cluster redundant docs for RSS (default: token-Jaccard).",
    )
    parser.add_argument("--cluster-threshold", type=float, default=0.55)
    parser.add_argument("--rerank", action="store_true", help="Rerank the provided docs per question.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=128, help="Cap generation length for speed/stability.")
    parser.add_argument(
        "--sim-metric",
        type=str,
        default="sas",
        choices=["sas", "f1"],
        help="Answer similarity for PLS/CS/RSS and ref-based quality (default: sas, a bi-encoder cosine).",
    )
    parser.add_argument(
        "--rss-per-cluster",
        type=int,
        default=1,
        help="How many docs per redundancy cluster to test for RSS (lower = faster).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallelism over rows (Ollama must handle it).")
    parser.add_argument("--out", type=Path, default=Path("reports/ragbench_interventional.parquet"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume if --out or its checkpoint already exist (skips processed row IDs).",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=25,
        help="Write checkpoint parquet every N processed rows (0 disables).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path (default: OUT + '.checkpoint.parquet').",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    parser.add_argument("--model", type=str, default=os.getenv("RAGOPS_LLM_MODEL", "qwen3:8b"))
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("ANTHROPIC_API_KEY", ""),
        help="API key for Claude (if using api.anthropic.com). Prefer setting ANTHROPIC_API_KEY env var.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.getenv("RAGOPS_JUDGE_MODEL", ""),
        help="If set, runs LLM-as-judge correlational scores (OpenAI-compatible).",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if args.config:
        df = df[df["config"] == args.config]
    if args.split:
        df = df[df["split"] == args.split]
    if args.offset:
        df = df.iloc[args.offset :]
    if args.limit:
        df = df.head(args.limit)
    if df.empty:
        print("No rows match the filters.", file=sys.stderr)
        sys.exit(1)

    update_pool = [str(x) for x in df["response"].dropna().tolist() if str(x).strip()]

    def _work(item):
        i, row = item
        try:
            row_key = str(row.get("id") or f"idx:{i}")
            res = evaluate_row(
                row.to_dict(),
                base_url=args.base_url,
                model=args.model,
                api_key=(args.api_key or None),
                judge_model=(args.judge_model or None),
                max_docs=args.max_docs,
                cluster_method=args.cluster_method,
                cluster_threshold=args.cluster_threshold,
                rerank=args.rerank,
                update_pool=update_pool,
                seed=int(args.seed),
                row_key=row_key,
                timeout=args.timeout,
                rss_per_cluster=args.rss_per_cluster,
                max_tokens=args.max_tokens,
                sim_metric=str(args.sim_metric),
            )
            merged = row.to_dict()
            merged.update(res.__dict__)
            return merged
        except Exception as exc:
            merged = row.to_dict()
            merged.update(
                {
                    "error": str(exc),
                    "base_answer": "",
                    "null_answer": "",
                    "delete_answer": "",
                    "update_answer": "",
                    "contradict_answer": "",
                    "base_quality": 0.0,
                    "pls": 1.0,
                    "avg_rss": 0.0,
                    "cs": 0.0,
                    "ar": 0.0,
                    "nr": 0.0,
                    "attrib_reliability": 0.0,
                    "delete_all_abstain": 0,
                    "delete_abstain": 0,
                    "update_changed": 0,
                    "contradict_conflict": 0,
                    "judge_faithfulness": None,
                    "judge_groundedness": None,
                }
            )
            return merged

    rows_out: List[Dict[str, Any]] = []
    done_ids: set[str] = set()
    checkpoint_path = args.checkpoint_path or args.out.with_suffix(args.out.suffix + ".checkpoint.parquet")

    if args.resume:
        for p in [args.out, checkpoint_path]:
            if not p.exists():
                continue
            try:
                existing = pd.read_parquet(p)
                rows_out.extend(existing.to_dict(orient="records"))
                if "id" in existing.columns:
                    done_ids.update(str(x) for x in existing["id"].dropna().tolist())
            except Exception as exc:
                print(f"WARNING: failed to read resume file {p}: {exc}", file=sys.stderr)

    if done_ids and "id" in df.columns:
        before = len(df)
        df = df[~df["id"].astype(str).isin(done_ids)]
        print(f"Resume: skipping {before - len(df)} already-processed rows", file=sys.stderr)

    def _checkpoint() -> None:
        if int(args.checkpoint_interval) <= 0:
            return
        if not rows_out:
            return
        try:
            pd.DataFrame(rows_out).to_parquet(checkpoint_path, index=False)
        except Exception as exc:
            print(f"WARNING: checkpoint write failed: {exc}", file=sys.stderr)

    if args.workers <= 1:
        for i, (_, row) in enumerate(df.iterrows()):
            rows_out.append(_work((i, row)))
            if (i + 1) % 5 == 0:
                print(f"Processed {i+1}/{len(df)} rows...", file=sys.stderr)
            if (i + 1) % int(args.checkpoint_interval) == 0:
                _checkpoint()
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        items = [(i, row) for i, (_, row) in enumerate(df.iterrows())]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_work, item) for item in items]
            done = 0
            for fut in as_completed(futs):
                rows_out.append(fut.result())
                done += 1
                if done % 10 == 0:
                    print(f"Completed {done}/{len(items)} rows...", file=sys.stderr)
                if done % int(args.checkpoint_interval) == 0:
                    _checkpoint()

    out_df = pd.DataFrame(rows_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Saved {len(out_df)} rows to {args.out}")

    mean_cols = [
        "base_quality",
        "pls",
        "avg_rss",
        "cs",
        "ar",
        "nr",
        "attrib_reliability",
        "delete_all_abstain",
        "delete_abstain",
        "update_changed",
        "contradict_conflict",
    ]
    means = out_df[mean_cols].mean(numeric_only=True)
    print("Means:")
    for k, v in means.items():
        print(f"  {k:20s}: {float(v):.3f}")


if __name__ == "__main__":
    main()

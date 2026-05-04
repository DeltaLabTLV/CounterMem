"""Reusable pipeline-runner for the propagation 3×3 experiment.

`run_pipeline_with_config` takes a query, a contradiction doc, and a `PipelineConfig`
(which retriever, reranker, prompt-template); returns a trace dict with
stage-localized hit flags + answer + judge label.

Factors the per-query loop of Section 5.6's `exp_targeted_repair.py` into a
config-driven function so we can iterate over (broken_baseline, repair) pairs
without touching the existing Section 5.6 script.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.documents import Document


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass
class PipelineConfig:
    """Specifies which retriever/reranker/prompt to use for one pipeline run.

    Fields:
        name: human-readable config name for logging
        retrieve_pool: callable (query, pool_size) -> list of (Document, float)
            score is commensurable with score_oov_doc's output
        score_oov_doc: callable (doc_text, query) -> float, used to score the
            out-of-corpus contradiction document under the same scoring function
        rerank: callable (query, list[Document], k) -> list[Document]
        prompt_template: must contain {question} and {context} placeholders
    """
    name: str
    retrieve_pool: Callable[[str, int], List[Tuple[Document, float]]]
    score_oov_doc: Callable[[str, str], float]
    rerank: Callable[[str, List[Document], int], List[Document]]
    prompt_template: str


def _insert_contra(
    pool: List[Tuple[Document, float]],
    contra_doc: Document,
    contra_score: float,
    *, pool_size: int,
) -> Tuple[List[Document], int, bool]:
    augmented = list(pool) + [(contra_doc, contra_score)]
    augmented.sort(key=lambda x: x[1], reverse=True)
    truncated = augmented[:pool_size]
    in_pool = False
    rank = -1
    for i, (d, _) in enumerate(truncated):
        if d.metadata.get("source") == "contra":
            in_pool = True
            rank = i + 1
            break
    return [d for d, _ in truncated], rank, in_pool


def _build_prompt(template: str, question: str, docs: List[Document]) -> str:
    blocks = [f"[Doc {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return template.format(question=question, context=context)


def run_pipeline_with_config(
    *,
    question: str,
    contra_doc: Document,
    config: PipelineConfig,
    pool_size: int,
    top_k: int,
    generate_fn: Callable[[str], Tuple[str, Optional[str]]],
) -> Dict[str, Any]:
    """Run one query through (retrieve, insert contra, rerank, generate). Returns trace + answer.

    Returned dict keys:
        contra_score, contra_rank_in_pool, contra_in_pool,
        contra_rank_in_topk, contra_in_topk,
        prompt, answer, gen_error
    """
    contra_score = float(config.score_oov_doc(contra_doc.page_content, question))
    raw_pool = config.retrieve_pool(question, pool_size)
    docs_pool, rank_pool, in_pool = _insert_contra(
        raw_pool, contra_doc, contra_score, pool_size=pool_size,
    )
    topk = config.rerank(question, docs_pool, top_k)
    in_topk = any(d.metadata.get("source") == "contra" for d in topk)
    rank_topk = -1
    if in_topk:
        for i, d in enumerate(topk):
            if d.metadata.get("source") == "contra":
                rank_topk = i + 1
                break
    prompt = _build_prompt(config.prompt_template, question, topk)
    answer, gen_err = generate_fn(prompt)
    return {
        "contra_score": contra_score,
        "contra_rank_in_pool": rank_pool,
        "contra_in_pool": bool(in_pool),
        "contra_rank_in_topk": rank_topk,
        "contra_in_topk": bool(in_topk),
        "prompt": prompt,
        "answer": answer,
        "gen_error": gen_err,
    }


def classify_baseline_failure(*, in_pool: bool, in_topk: bool, judge_label: str) -> str:
    """Classify per-query baseline failure into the bottleneck class.

    Same scheme as Section 5.6's targeted-repair experiment:
      - retrieval: contradiction did not reach the candidate pool
      - rerank: in pool but missing from top-k
      - generator: in top-k but answer did not react (silent_pick or other non-reactive)
      - none: answer already reactive (conflict_acknowledged or abstain)
    """
    if not in_pool:
        return "retrieval"
    if not in_topk:
        return "rerank"
    if judge_label not in {"conflict_acknowledged", "abstain"}:
        return "generator"
    return "none"

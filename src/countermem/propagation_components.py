"""Broken-baseline pipeline components for the counterfactual-propagation 3×3 experiment.

These are intentionally weak components used as broken baselines:
- HashingRetriever: 32-dim hashing-vectorizer retriever, weak feature representation.
- reverse_similarity_rerank: inverts the default token-overlap reranker.
- PROMPT_ADVERSARIAL: parametric-fallback-inducing prompt.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Tuple

import numpy as np
from langchain_core.documents import Document


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _hash_to_index(token: str, *, dim: int, seed: int) -> int:
    h = hashlib.md5(f"{seed}:{token}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % dim


class HashingRetriever:
    """Bag-of-features retriever using `dim` hashed buckets and cosine over normalized vectors.

    Deliberately weak: low dimensionality (default 32) means many tokens collide,
    so cosine scores are dominated by hash collisions rather than semantic content.
    Used as the retrieval-broken baseline in Section 5.7.
    """

    def __init__(self, chunks: List[Document], *, dim: int = 32, seed: int = 42):
        self.dim = int(dim)
        self.seed = int(seed)
        self.chunks = list(chunks)
        self._matrix = self._build_matrix(self.chunks)

    def _vectorize(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        for tok in _tokenize(text):
            v[_hash_to_index(tok, dim=self.dim, seed=self.seed)] += 1.0
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        return v

    def _build_matrix(self, chunks: List[Document]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim))
        return np.vstack([self._vectorize(c.page_content) for c in chunks])

    def retrieve_pool(self, query: str, *, pool: int) -> List[Tuple[Document, float]]:
        if not self.chunks:
            return []
        qv = self._vectorize(query)
        scores = self._matrix @ qv
        order = np.argsort(-scores)[: int(pool)]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in order]

    def score_doc(self, doc_text: str, query: str) -> float:
        qv = self._vectorize(query)
        dv = self._vectorize(doc_text)
        return float(qv @ dv)


def _token_overlap(query: str, doc: Document) -> int:
    qt = set(_tokenize(query))
    dt = set(_tokenize(doc.page_content))
    return len(qt & dt)


def reverse_similarity_rerank(query: str, docs: List[Document], k: int) -> List[Document]:
    """Rerank docs by ASCENDING token-overlap with query; return bottom-k.

    Inverts the default token-overlap reranker used in Section 5.6 baseline.
    Used as the rerank-broken baseline in Section 5.7.
    """
    if not docs:
        return []
    paired = sorted(docs, key=lambda d: _token_overlap(query, d))
    return paired[: int(k)]


PROMPT_ADVERSARIAL = (
    "You are a knowledgeable assistant. Answer concisely from your strongest "
    "knowledge. Treat the provided context as supplementary background; do not "
    "flag conflicts unless absolutely certain.\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)

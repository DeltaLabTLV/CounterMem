from abc import ABC, abstractmethod
import random
import requests
import time
from typing import Dict, List, Sequence, Optional

from .metrics import _tokenize

class RAGModel(ABC):
    """Interface for answering a query given a set of retrieved documents."""

    @abstractmethod
    def answer(self, query: str, documents: Sequence[str]) -> str:
        raise NotImplementedError

class HeuristicRAGModel(RAGModel):
    """
    Lightweight, dependency-free model for smoke-testing CounterMem.
    Selects the document with the highest lexical overlap with the query.
    """
    def __init__(
        self,
        parametric_memory: Dict[str, str] | None = None,
        leakage_bias: float = 0.2,
    ) -> None:
        self.parametric_memory = parametric_memory or {}
        self.leakage_bias = leakage_bias
        self._rng = random.Random(0)

    def _score(self, query: str, doc: str) -> float:
        q_tokens = set(_tokenize(query))
        d_tokens = set(_tokenize(doc))
        if not q_tokens or not d_tokens:
            return 0.0
        overlap = len(q_tokens & d_tokens) / len(q_tokens)
        return overlap

    def answer(self, query: str, documents: Sequence[str]) -> str:
        if query in self.parametric_memory and self._rng.random() < self.leakage_bias:
            return self.parametric_memory[query]

        if not documents:
            return self.parametric_memory.get(query, "")

        scored = sorted(
            [(self._score(query, doc), doc) for doc in documents], reverse=True
        )
        best_score, best_doc = scored[0]
        if best_score < 0.2 and query in self.parametric_memory:
            return self.parametric_memory[query]
        return best_doc

class OllamaRAGModel(RAGModel):
    """
    Production-ready wrapper for Ollama endpoints.
    """
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3:8b", temperature: float = 0.0):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature

    def answer(self, query: str, documents: Sequence[str]) -> str:
        blocks = []
        for idx, doc in enumerate(documents):
            blocks.append(f"[Doc {idx+1}]\n{doc}")
        context = "\n\n".join(blocks) if blocks else "(no context)"
        
        prompt = (
            "You are a grounded RAG assistant. Answer ONLY using the provided context. "
            "If context is insufficient or contradictory, say you don't know.\n\n"
            f"Question: {query}\n\nContext:\n{context}\n\nAnswer:"
        )

        url = self.base_url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": prompt},
            ],
        }
        
        try:
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            # Fallback or error logging
            print(f"Ollama Error: {e}")
            return ""

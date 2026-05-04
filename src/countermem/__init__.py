"""
CounterMem evaluation utilities for counterfactual attribution in RAG systems.
"""

from .dataset import QAExample, load_dataset
from .metrics import (
    answer_similarity,
    cluster_documents,
    combined_attribution_score,
    format_interval,
    overlap_f1,
)
from .model import HeuristicRAGModel, RAGModel
from .pipeline import CounterMemEvaluator, CounterMemResult

__all__ = [
    "QAExample",
    "load_dataset",
    "answer_similarity",
    "cluster_documents",
    "combined_attribution_score",
    "format_interval",
    "overlap_f1",
    "HeuristicRAGModel",
    "RAGModel",
    "CounterMemEvaluator",
    "CounterMemResult",
]

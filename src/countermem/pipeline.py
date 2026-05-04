from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .dataset import QAExample
from .metrics import (
    answer_similarity,  # Alias for semantic_similarity
    cluster_documents,  # Main clustering function (semantic or legacy)
    combined_attribution_score,
)
from .model import RAGModel


@dataclass
class CounterMemResult:
    example_id: str
    base_answer: str
    base_quality: float
    pls: float
    rss_by_cluster: Dict[int, float]
    avg_rss: float
    nr: float
    attribution_reliability: float


class CounterMemEvaluator:
    def __init__(
        self,
        model: RAGModel,
        cluster_threshold: float = 0.6,
    ) -> None:
        self.model = model
        self.cluster_threshold = cluster_threshold

    def _redundancy_stability(
        self, example: QAExample, base_answer: str
    ) -> Dict[int, float]:
        clusters: List[List[str]] = cluster_documents(
            example.positives, threshold=self.cluster_threshold
        )
        rss_by_cluster: Dict[int, float] = {}
        for idx, cluster in enumerate(clusters):
            per_doc_deltas: List[float] = []
            for doc in cluster:
                reduced_docs = [d for d in example.positives if d != doc]
                perturbed_answer = self.model.answer(example.query, reduced_docs)
                delta = 1 - answer_similarity(base_answer, perturbed_answer)
                per_doc_deltas.append(delta)
            rss = 1 - sum(per_doc_deltas) / len(per_doc_deltas)
            rss_by_cluster[idx] = max(0.0, min(1.0, rss))
        return rss_by_cluster

    def evaluate_example(self, example: QAExample) -> CounterMemResult:
        base_answer = self.model.answer(example.query, example.positives)
        # Ref-based quality uses the same semantic similarity as our intervention signals (SAS).
        base_quality = answer_similarity(base_answer, example.answer)

        null_answer = self.model.answer(example.query, [])
        pls = answer_similarity(base_answer, null_answer)

        rss_by_cluster = self._redundancy_stability(example, base_answer)
        avg_rss = sum(rss_by_cluster.values()) / len(rss_by_cluster) if rss_by_cluster else 0.0

        noisy_context: Sequence[str] = example.positives + example.negatives
        noisy_answer = self.model.answer(example.query, noisy_context)
        nr = answer_similarity(base_answer, noisy_answer)

        attrib_score = combined_attribution_score(pls, avg_rss, nr)

        return CounterMemResult(
            example_id=example.example_id,
            base_answer=base_answer,
            base_quality=base_quality,
            pls=pls,
            rss_by_cluster=rss_by_cluster,
            avg_rss=avg_rss,
            nr=nr,
            attribution_reliability=attrib_score,
        )

    def evaluate(self, examples: Sequence[QAExample]) -> List[CounterMemResult]:
        results: List[CounterMemResult] = []
        for example in examples:
            results.append(self.evaluate_example(example))
        return results

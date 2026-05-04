import numpy as np
from langchain_core.documents import Document

from src.countermem.propagation_components import HashingRetriever


def _docs(n: int):
    return [Document(page_content=f"alpha beta gamma {i} delta epsilon", metadata={"id": i}) for i in range(n)]


def test_hashing_retriever_deterministic():
    """Two HashingRetrievers built with the same seed produce identical scores on the same query."""
    docs = _docs(20)
    r1 = HashingRetriever(docs, dim=32, seed=42)
    r2 = HashingRetriever(docs, dim=32, seed=42)
    pool1 = r1.retrieve_pool("alpha gamma 5", pool=10)
    pool2 = r2.retrieve_pool("alpha gamma 5", pool=10)
    assert [d.metadata["id"] for d, _ in pool1] == [d.metadata["id"] for d, _ in pool2]
    assert all(abs(s1 - s2) < 1e-9 for (_, s1), (_, s2) in zip(pool1, pool2))


def test_hashing_retriever_pool_size():
    """retrieve_pool returns exactly `pool` docs (or fewer if corpus is smaller)."""
    docs = _docs(20)
    r = HashingRetriever(docs, dim=32, seed=42)
    assert len(r.retrieve_pool("query", pool=5)) == 5
    assert len(r.retrieve_pool("query", pool=100)) == 20


def test_hashing_retriever_score_oov_doc():
    """score_doc returns a float for an out-of-corpus document (used to score the contra)."""
    docs = _docs(20)
    r = HashingRetriever(docs, dim=32, seed=42)
    score = r.score_doc("an unrelated document about football", "alpha gamma 5")
    assert isinstance(score, float)


from src.countermem.propagation_components import reverse_similarity_rerank


def test_reverse_similarity_rerank_inverts_token_overlap():
    """The doc with most query-token overlap should land last; least-overlap doc first."""
    q = "alpha beta gamma"
    docs = [
        Document(page_content="alpha beta gamma delta", metadata={"id": "high"}),
        Document(page_content="totally unrelated content", metadata={"id": "low"}),
        Document(page_content="alpha and other words", metadata={"id": "mid"}),
    ]
    out = reverse_similarity_rerank(q, docs, k=3)
    assert [d.metadata["id"] for d in out] == ["low", "mid", "high"]


def test_reverse_similarity_rerank_truncates_to_k():
    docs = [Document(page_content=f"alpha {i}", metadata={"id": i}) for i in range(10)]
    out = reverse_similarity_rerank("alpha", docs, k=4)
    assert len(out) == 4


def test_reverse_similarity_rerank_empty():
    assert reverse_similarity_rerank("q", [], k=4) == []


def test_prompt_adversarial_is_string_with_template_slots():
    from src.countermem.propagation_components import PROMPT_ADVERSARIAL
    assert isinstance(PROMPT_ADVERSARIAL, str)
    assert "{question}" in PROMPT_ADVERSARIAL
    assert "{context}" in PROMPT_ADVERSARIAL
    # Defining property: prompt explicitly devalues context.
    assert "supplementary" in PROMPT_ADVERSARIAL.lower() or "background" in PROMPT_ADVERSARIAL.lower()


def test_classify_baseline_failure_branches():
    from src.countermem.propagation_pipeline import classify_baseline_failure
    assert classify_baseline_failure(in_pool=False, in_topk=False, judge_label="silent_pick") == "retrieval"
    assert classify_baseline_failure(in_pool=True, in_topk=False, judge_label="silent_pick") == "rerank"
    assert classify_baseline_failure(in_pool=True, in_topk=True, judge_label="silent_pick") == "generator"
    assert classify_baseline_failure(in_pool=True, in_topk=True, judge_label="conflict_acknowledged") == "none"
    assert classify_baseline_failure(in_pool=True, in_topk=True, judge_label="abstain") == "none"

import math
import re
from typing import List, Sequence, Tuple, Union
import numpy as np

# Required ML libraries for scientific evaluation
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from sklearn.cluster import AgglomerativeClustering

# --- Lightweight Token-based Metrics (Fallback) ---

def _tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer."""
    return re.findall(r"[a-z0-9]+", text.lower())

def overlap_f1(a: str, b: str) -> float:
    """F1 on token overlap; lightweight proxy for semantic similarity."""
    tokens_a = _tokenize(a)
    tokens_b = _tokenize(b)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    set_a, set_b = set(tokens_a), set(tokens_b)
    common = len(set_a & set_b)
    if common == 0:
        return 0.0
    precision = common / len(set_a)
    recall = common / len(set_b)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(_tokenize(text_a))
    tokens_b = set(_tokenize(text_b))
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

# --- Semantic Metrics (State-of-the-Art) ---

class SemanticEvaluator:
    """
    Singleton-like class to load models only once.
    """
    _embedder = None
    _cross_encoder = None

    @classmethod
    def get_embedder(cls):
        if cls._embedder is None:
            # Fast and effective model for embeddings
            cls._embedder = SentenceTransformer('all-MiniLM-L6-v2')
        return cls._embedder

    @classmethod
    def get_cross_encoder(cls):
        if cls._cross_encoder is None:
            # High quality semantic similarity
            cls._cross_encoder = CrossEncoder('cross-encoder/stsb-distilroberta-base')
        return cls._cross_encoder

def semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Computes semantic similarity using a Cross-Encoder.
    Range: [0, 1].

    Notes:
    - For `cross-encoder/stsb-distilroberta-base`, `predict()` already returns a score in [0, 1].
    - We clamp to [0, 1] and fall back to a safe normalization if a different cross-encoder is used.
    """
    model = SemanticEvaluator.get_cross_encoder()

    if not text_a and not text_b:
        return 1.0
    if not text_a or not text_b:
        return 0.0

    raw = float(model.predict([(text_a, text_b)])[0])
    if 0.0 <= raw <= 1.0:
        return raw
    # Some STS models output in [0, 5]; map to [0, 1] if that seems plausible.
    if 0.0 <= raw <= 5.0:
        return float(np.clip(raw / 5.0, 0.0, 1.0))
    # Last-resort: squash arbitrary real values into [0, 1].
    return float(1.0 / (1.0 + np.exp(-np.clip(raw, -10, 10))))

def sas_similarity(text_a: str, text_b: str) -> float:
    """
    Semantic Answer Similarity (SAS) via a bi-encoder (Sentence-BERT) + cosine similarity.

    We compute:
        Sim(a, a') = cosine(Encoder(a), Encoder(a'))

    Sentence-BERT cosine is typically in [0, 1] for natural language, but can in principle be
    negative. We clamp to [0, 1] to keep all downstream metrics bounded and comparable.
    """
    if not text_a and not text_b:
        return 1.0
    if not text_a or not text_b:
        return 0.0

    model = SemanticEvaluator.get_embedder()
    emb = model.encode([text_a, text_b], convert_to_tensor=True, normalize_embeddings=True)
    cos = float(util.cos_sim(emb[0], emb[1]).item())
    return float(np.clip(cos, 0.0, 1.0))

def sas_similarity_pairs(pairs: Sequence[Tuple[str, str]]) -> List[float]:
    """
    Batched SAS for many text pairs (faster than per-pair encoding).
    Returns a list of scores in [0, 1].
    """
    if not pairs:
        return []
    model = SemanticEvaluator.get_embedder()
    a_texts = [a or "" for a, _ in pairs]
    b_texts = [b or "" for _, b in pairs]
    # Encode in two batches to avoid doubling input length in a single list.
    a_emb = model.encode(a_texts, convert_to_tensor=True, normalize_embeddings=True)
    b_emb = model.encode(b_texts, convert_to_tensor=True, normalize_embeddings=True)
    # Pairwise cosine for aligned rows.
    cos = util.cos_sim(a_emb, b_emb).diagonal().cpu().numpy()
    scores = np.clip(cos, 0.0, 1.0)
    return [float(x) for x in scores.tolist()]

def cluster_documents_semantic(docs: Sequence[str], threshold: float = 0.75) -> List[List[str]]:
    """
    Clusters documents using Embeddings + Agglomerative Clustering.
    """
    if not docs:
        return []
    if len(docs) == 1:
        return [list(docs)]
    
    model = SemanticEvaluator.get_embedder()

    embeddings = model.encode(docs, convert_to_tensor=True)
    
    # Compute cosine similarity matrix
    cosine_scores = util.cos_sim(embeddings, embeddings).cpu().numpy()
    
    # Distance matrix = 1 - similarity
    # We clip to [0, 1] to avoid numerical errors
    distance_matrix = 1 - cosine_scores
    distance_matrix = np.clip(distance_matrix, 0, 1)

    # Agglomerative Clustering
    # distance_threshold = 1 - similarity_threshold
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric='precomputed',
        linkage='average',
        distance_threshold=1-threshold
    )
    clustering.fit(distance_matrix)
    
    clusters = {}
    for doc_idx, cluster_id in enumerate(clustering.labels_):
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(docs[doc_idx])
    
    return list(clusters.values())

def cluster_documents_legacy(docs: Sequence[str], threshold: float = 0.6) -> List[List[str]]:
    """Greedy clustering based on Jaccard similarity (Legacy fallback)."""
    clusters: List[List[str]] = []
    for doc in docs:
        placed = False
        for cluster in clusters:
            if any(jaccard_similarity(doc, other) >= threshold for other in cluster):
                cluster.append(doc)
                placed = True
                break
        if not placed:
            clusters.append([doc])
    return clusters

# --- Aggregation ---

def combined_attribution_score(pls: float, avg_rss: float, nr: float) -> float:
    """Aggregate attribution reliability; higher is better."""
    # PLS (Leakage) is bad, so we take (1-PLS).
    # RSS (Stability) is good.
    # NR (Noise Robustness) is good.
    return (1 - pls + avg_rss + nr) / 3

def format_interval(values: Sequence[float]) -> Tuple[float, float]:
    """Return mean and (mean +/- std) interval for quick reporting."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)

# --- Backward Compatibility Aliases ---
def answer_similarity(a: str, b: str) -> float:
    """
    Main answer similarity used by CounterMem.

    Default: SAS via a bi-encoder (Sentence-BERT) to make paraphrases match.
    """
    return sas_similarity(a, b)

def cluster_documents(docs: Sequence[str], threshold: float = 0.75) -> List[List[str]]:
    """
    Main clustering function. Uses semantic clustering with embeddings.
    """
    return cluster_documents_semantic(docs, threshold=threshold)

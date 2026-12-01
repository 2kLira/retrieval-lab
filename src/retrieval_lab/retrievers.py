"""First-stage retrievers: lexical, dense, and their fusion.

Every retriever scores all chunks and returns ranked ``Hit``s. Scores are
comparable only within one retriever, which is why hybrid search fuses
ranks (RRF) rather than raw scores.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from .chunking import Chunk
from .embeddings import Embedder
from .text import tokenize

__all__ = [
    "BM25Retriever",
    "DenseRetriever",
    "Hit",
    "HybridRetriever",
    "PRFRetriever",
    "Retriever",
    "reciprocal_rank_fusion",
    "top_k",
]

Scores = NDArray[np.float32]


class Hit(NamedTuple):
    chunk_idx: int
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


def top_k(scores: Scores, k: int) -> list[Hit]:
    """Highest scores first; ties broken by chunk index so every platform agrees."""
    order = np.argsort(-scores, kind="stable")[:k]
    return [Hit(int(i), float(scores[i])) for i in order]


class BM25Retriever:
    """Okapi BM25 over stemmed, accent-folded tokens."""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.4, b: float = 0.75, contextual: bool = True) -> None:
        self.k1, self.b = k1, b
        docs = [tokenize(c.index_text(contextual)) for c in chunks]
        self.tf: list[Counter[str]] = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.lengths.mean())
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf: dict[str, float] = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score_terms(self, terms: Mapping[str, float]) -> Scores:
        """BM25 with a weight per query term (1.0 for a plain query)."""
        out = np.zeros(len(self.tf), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
            for term, weight in terms.items():
                f = tf.get(term)
                if f:
                    out[i] += weight * self.idf[term] * f * (self.k1 + 1) / (f + norm)
        return out

    def scores(self, query: str) -> Scores:
        return self.score_terms(Counter(tokenize(query)))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Only chunks sharing at least one term. A zero score is not a retrieval, it is a tie."""
        return [h for h in top_k(self.scores(query), k) if h.score > 0]


class PRFRetriever:
    """BM25 with pseudo relevance feedback (RM3 style).

    Assume the top ``docs`` results are relevant, take their most
    distinctive terms and query again with those terms at a lower weight.
    A model-free answer to vocabulary mismatch.
    """

    name = "bm25+prf"

    def __init__(self, bm25: BM25Retriever, docs: int = 3, terms: int = 8, weight: float = 0.3) -> None:
        self.bm25, self.docs, self.terms, self.weight = bm25, docs, terms, weight

    def expanded(self, query: str) -> dict[str, float]:
        original = Counter(tokenize(query))
        terms: dict[str, float] = {t: float(c) for t, c in original.items()}
        pool: Counter[str] = Counter()
        for i, _ in self.bm25.search(query, self.docs):
            for t, f in self.bm25.tf[i].items():
                pool[t] += (f / self.bm25.lengths[i]) * self.bm25.idf[t]
        for t, _ in pool.most_common():
            if len(terms) >= len(original) + self.terms:
                break
            terms.setdefault(t, self.weight)
        return terms

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return [h for h in top_k(self.bm25.score_terms(self.expanded(query)), k) if h.score > 0]


class DenseRetriever:
    """Exact cosine search.

    At this scale a matrix product beats any approximate index; plugging in
    FAISS or pgvector would only change ``scores``.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, contextual: bool = True) -> None:
        texts = [c.index_text(contextual) for c in chunks]
        self.embedder = embedder.fit(texts)
        self.matrix = embedder.embed_passages(texts)
        self.name = f"dense:{embedder.name}"

    def scores(self, query: str) -> Scores:
        return self.matrix @ self.embedder.embed_query(query)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return top_k(self.scores(query), k)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]], k: int = 60, weights: Sequence[float] | None = None
) -> list[Hit]:
    """Sum of weight / (k + rank) across rankings. Only positions matter, never raw scores."""
    weights = weights if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking):
            fused[hit.chunk_idx] = fused.get(hit.chunk_idx, 0.0) + weight / (k + rank + 1)
    return [Hit(i, s) for i, s in sorted(fused.items(), key=lambda kv: -kv[1])]


class HybridRetriever:
    name = "hybrid-rrf"

    def __init__(
        self,
        lexical: BM25Retriever,
        dense: DenseRetriever,
        depth: int = 50,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        self.lexical, self.dense = lexical, dense
        self.depth, self.rrf_k, self.weights = depth, rrf_k, weights

    def search(self, query: str, k: int = 10) -> list[Hit]:
        lists = [self.lexical.search(query, self.depth), self.dense.search(query, self.depth)]
        return reciprocal_rank_fusion(lists, k=self.rrf_k, weights=self.weights)[:k]

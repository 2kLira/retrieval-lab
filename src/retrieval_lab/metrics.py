"""Ranking metrics with binary relevance. All take a ranked list of chunk indices."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence

__all__ = ["METRICS", "hit_at", "ndcg_at", "reciprocal_rank"]

Ranking = Sequence[int]
Relevant = Collection[int]


def hit_at(ranked: Ranking, relevant: Relevant, k: int) -> float:
    """1.0 if any relevant chunk appears in the first ``k`` positions."""
    return float(any(i in relevant for i in ranked[:k]))


def reciprocal_rank(ranked: Ranking, relevant: Relevant, k: int = 10) -> float:
    for rank, i in enumerate(ranked[:k]):
        if i in relevant:
            return 1.0 / (rank + 1)
    return 0.0


def ndcg_at(ranked: Ranking, relevant: Relevant, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(r + 2) for r, i in enumerate(ranked[:k]) if i in relevant)
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


METRICS: dict[str, Callable[[Ranking, Relevant], float]] = {
    "hit@1": lambda r, rel: hit_at(r, rel, 1),
    "recall@5": lambda r, rel: hit_at(r, rel, 5),
    "mrr@10": lambda r, rel: reciprocal_rank(r, rel, 10),
    "ndcg@10": lambda r, rel: ndcg_at(r, rel, 10),
}

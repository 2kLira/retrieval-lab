"""Knowing when not to answer.

The reranker's probability is trained to order chunks *within* one query,
so it is a poor signal for comparing *across* queries ("is the answer in
here at all?"). This module trains a separate query-level classifier and
picks its threshold on training folds only, targeting a fixed share of
answerable questions kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .text import tokenize

if TYPE_CHECKING:
    from .pipeline import RAGIndex

__all__ = ["QUERY_FEATURES", "Abstainer", "abstention_cv", "query_features"]

QUERY_FEATURES: list[str] = [
    "oov_rate",  # share of query terms that appear nowhere in the corpus
    "bm25_top",  # best BM25 score
    "dense_top",  # best cosine similarity
    "rerank_top",  # reranker probability of its rank 1
    "top_coverage",  # share of query terms present in the rank 1 chunk
]


def query_features(index: RAGIndex, query: str, top_chunk: int, rerank_prob: float) -> list[float]:
    q = set(tokenize(query)) or {""}
    top_terms = set(tokenize(index.chunks[top_chunk].index_text()))
    return [
        sum(t not in index.bm25.idf for t in q) / len(q),
        float(index.bm25.scores(query).max()),
        float(index.dense.scores(query).max()),
        rerank_prob,
        len(q & top_terms) / len(q),
    ]


class Abstainer:
    def __init__(self, keep_answerable: float = 0.8) -> None:
        if not 0 < keep_answerable <= 1:
            raise ValueError("keep_answerable must be in (0, 1]")
        self.keep = keep_answerable
        self.model: Pipeline = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        )
        self.threshold = 0.5

    def fit(self, X: NDArray[np.floating], answerable: NDArray[np.bool_]) -> Abstainer:
        self.model.fit(X, answerable.astype(int))
        p = self.score(X)
        # the lowest score among the answerable share we promise to keep
        self.threshold = float(np.quantile(p[answerable], 1 - self.keep))
        return self

    def score(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)

    def should_answer(self, features: Sequence[float]) -> bool:
        return bool(self.score(np.asarray([features]))[0] >= self.threshold)


def abstention_cv(
    X: NDArray[np.floating],
    answerable: NDArray[np.bool_],
    keep: float = 0.8,
    folds: int = 5,
    seed: int = 21,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Out-of-fold scores and answer decisions.

    Folds are stratified so every one of them contains unanswerable questions.
    """
    rng = np.random.default_rng(seed)
    pos = rng.permutation(np.flatnonzero(answerable))
    neg = rng.permutation(np.flatnonzero(~answerable))
    fold_of = np.empty(len(X), dtype=int)
    fold_of[pos] = np.arange(len(pos)) % folds
    fold_of[neg] = np.arange(len(neg)) % folds

    scores = np.zeros(len(X))
    answer = np.zeros(len(X), dtype=bool)
    for f in range(folds):
        train, test = fold_of != f, fold_of == f
        gate = Abstainer(keep).fit(X[train], answerable[train])
        scores[test] = gate.score(X[test])
        answer[test] = scores[test] >= gate.threshold
    return scores, answer

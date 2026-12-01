"""Second-stage rerankers.

The first stage is tuned for recall (get the right chunk somewhere in the
top 20); the reranker is tuned for precision (put it first).

``FeatureReranker`` is a small learning-to-rank model: nine interpretable
features per (query, chunk) pair and a logistic regression on top. It is
evaluated with question-level cross validation so no question is scored by
a model that saw it.

``CrossEncoderReranker`` is the drop-in production option.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .chunking import Chunk
from .embeddings import LSAEmbedder
from .retrievers import BM25Retriever, DenseRetriever, Hit
from .text import fold, split_sentences, tokenize

__all__ = ["EXTENDED_FEATURES", "FEATURES", "FEATURE_SETS", "CrossEncoderReranker", "FeatureReranker", "Reranker"]

FEATURES: list[str] = [
    "bm25_rel",  # BM25 score / best BM25 score among candidates
    "dense_cos",  # cosine similarity from the dense retriever
    "dense_gap",  # cosine minus best cosine among candidates
    "first_stage_rr",  # 1 / (rank in the fused list)
    "q_coverage",  # share of query terms found anywhere in the chunk
    "heading_hits",  # share of query terms found in the section heading
    "best_sentence",  # coverage of the single best matching sentence
    "bigram_overlap",  # share of query bigrams present in the chunk
    "number_match",  # query mentions a number the chunk also contains
]

# Optional second group, selected on the dev set (see tune.py).
EXTENDED_FEATURES: list[str] = [
    "char_sim",  # raw char n-gram TF-IDF cosine, query vs chunk (no SVD compression)
    "char_sim_heading",  # same, query vs section heading
    "bm25_rank_rr",  # 1 / rank of this candidate by BM25 among the candidates
    "dense_rank_rr",  # 1 / rank of this candidate by cosine among the candidates
]

FEATURE_SETS: dict[str, list[str]] = {"base": FEATURES, "extended": FEATURES + EXTENDED_FEATURES}


class Reranker(Protocol):
    name: str

    def fit(
        self, queries: Sequence[str], candidates: Sequence[Sequence[Hit]], labels: Sequence[Sequence[int]]
    ) -> Reranker: ...

    def rerank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]: ...


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    return set(pairwise(tokens))


def _inverse_rank(values: NDArray[np.floating]) -> NDArray[np.float32]:
    """1 / (1 + rank) of each value, highest first; ties keep candidate order."""
    ranks = np.empty(len(values), dtype=np.float32)
    ranks[np.argsort(-values, kind="stable")] = np.arange(len(values), dtype=np.float32)
    return np.asarray(1.0 / (1.0 + ranks), dtype=np.float32)


class FeatureReranker:
    name = "ltr-logreg"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        bm25: BM25Retriever,
        dense: DenseRetriever,
        C: float = 1.0,
        feature_set: str = "base",
        char_ngrams: tuple[int, int] = (3, 5),
    ) -> None:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}")
        self.bm25, self.dense = bm25, dense
        self.feature_set = feature_set
        self.features = FEATURE_SETS[feature_set]
        self.model: Pipeline = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        )
        self._body = [set(tokenize(c.body)) for c in chunks]
        self._head = [set(tokenize(c.heading)) for c in chunks]
        self._sentences = [[set(tokenize(s)) for s in split_sentences(c.body)] for c in chunks]
        self._bigrams = [_bigrams(tokenize(c.body)) for c in chunks]
        if feature_set == "extended":
            self._char = self._char_vectorizer(chunks, char_ngrams)
            self._char_body = self._char.transform([c.index_text() for c in chunks])
            self._char_head = self._char.transform([c.heading for c in chunks])

    def _char_vectorizer(self, chunks: Sequence[Chunk], ngrams: tuple[int, int]) -> TfidfVectorizer:
        """Reuse the LSA embedder's fitted vectorizer when it matches, so the browser port needs one vocabulary."""
        emb = self.dense.embedder
        if isinstance(emb, LSAEmbedder) and emb.vectorizer is not None and emb.ngrams == ngrams:
            return emb.vectorizer
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngrams, preprocessor=fold, sublinear_tf=True)
        return vec.fit([c.index_text() for c in chunks])

    def featurize(self, query: str, candidates: Sequence[Hit]) -> NDArray[np.float32]:
        q = tokenize(query)
        qs = set(q) or {""}
        qb = _bigrams(q)
        numbers = {t for t in q if any(ch.isdigit() for ch in t)}
        idx = [h.chunk_idx for h in candidates]
        b = self.bm25.scores(query)[idx]
        d = self.dense.scores(query)[idx]
        b_max, d_max = max(float(b.max()), 1e-9), float(d.max())

        rows = []
        for rank, ci in enumerate(idx):
            terms = self._body[ci] | self._head[ci]
            rows.append(
                [
                    b[rank] / b_max,
                    d[rank],
                    d[rank] - d_max,
                    1.0 / (rank + 1),
                    len(qs & terms) / len(qs),
                    len(qs & self._head[ci]) / len(qs),
                    max((len(qs & s) / len(qs) for s in self._sentences[ci]), default=0.0),
                    len(qb & self._bigrams[ci]) / len(qb) if qb else 0.0,
                    float(bool(numbers & self._body[ci])),
                ]
            )
        base = np.asarray(rows, dtype=np.float32)
        if self.feature_set == "base":
            return base
        qv = self._char.transform([query])
        extended = np.column_stack(
            [
                (self._char_body[idx] @ qv.T).toarray().ravel(),
                (self._char_head[idx] @ qv.T).toarray().ravel(),
                _inverse_rank(b),
                _inverse_rank(d),
            ]
        ).astype(np.float32)
        return np.hstack([base, extended])

    def fit(
        self, queries: Sequence[str], candidates: Sequence[Sequence[Hit]], labels: Sequence[Sequence[int]]
    ) -> FeatureReranker:
        X = np.vstack([self.featurize(q, c) for q, c in zip(queries, candidates, strict=True)])
        y = np.concatenate([np.asarray(lab) for lab in labels])
        self.model.fit(X, y)
        return self

    def fit_matrix(self, X: NDArray[np.floating], y: NDArray[np.integer]) -> FeatureReranker:
        """Fit on features computed elsewhere, e.g. cross-fitted on per-fold indexes."""
        self.model.fit(X, y)
        return self

    def rerank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]:
        p = self.model.predict_proba(self.featurize(query, candidates))[:, 1]
        order = np.argsort(-p, kind="stable")
        return [Hit(candidates[i].chunk_idx, float(p[i])) for i in order]

    def weights(self) -> dict[str, float]:
        coef = self.model[-1].coef_[0]
        return {f: float(w) for f, w in zip(self.features, coef, strict=True)}


class CrossEncoderReranker:  # pragma: no cover - needs model downloads, exercised by `eval --backend hf`
    """Pretrained cross encoder; nothing to fit."""

    def __init__(self, chunks: Sequence[Chunk], model: str = "BAAI/bge-reranker-v2-m3") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError('the cross encoder needs: pip install -e ".[hf]"') from exc
        self.chunks = chunks
        self.model = CrossEncoder(model)
        self.name = model.rsplit("/", 1)[-1]

    def fit(self, *_: object) -> CrossEncoderReranker:
        return self

    def rerank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]:
        pairs = [(query, self.chunks[h.chunk_idx].index_text()) for h in candidates]
        scores = np.asarray(self.model.predict(pairs))
        order = np.argsort(-scores, kind="stable")
        return [Hit(candidates[i].chunk_idx, float(scores[i])) for i in order]

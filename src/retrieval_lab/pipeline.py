"""The assembled system: build once, then retrieve, rerank and decide whether to answer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .abstain import Abstainer, query_features
from .chunking import Chunk, load_corpus
from .config import DEFAULT, Config
from .embeddings import Embedder, LSAEmbedder
from .evaluate import Question
from .rerank import FeatureReranker
from .retrievers import BM25Retriever, DenseRetriever, Hit, HybridRetriever

__all__ = ["Backend", "RAGIndex", "make_embedder"]

Backend = Literal["offline", "hf"]


def make_embedder(backend: Backend, config: Config = DEFAULT) -> Embedder:
    if backend == "offline":
        return LSAEmbedder(dims=config.lsa_dims, seed=config.seed, ngrams=config.char_ngrams)
    if backend == "hf":
        from .embeddings import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown backend {backend!r}")


@dataclass
class RAGIndex:
    chunks: list[Chunk]
    bm25: BM25Retriever
    dense: DenseRetriever
    hybrid: HybridRetriever
    config: Config = DEFAULT
    reranker: FeatureReranker | None = None
    gate: Abstainer | None = None

    @classmethod
    def from_chunks(
        cls, chunks: list[Chunk], backend: Backend = "offline", config: Config = DEFAULT, contextual: bool | None = None
    ) -> RAGIndex:
        ctx = config.contextual_headers if contextual is None else contextual
        bm25 = BM25Retriever(chunks, k1=config.bm25_k1, b=config.bm25_b, contextual=ctx)
        dense = DenseRetriever(chunks, make_embedder(backend, config), contextual=ctx)
        hybrid = HybridRetriever(
            bm25, dense, depth=config.fusion_depth, rrf_k=config.rrf_k, weights=config.fusion_weights
        )
        return cls(chunks, bm25, dense, hybrid, config)

    @classmethod
    def build(cls, backend: Backend = "offline", config: Config = DEFAULT, contextual: bool | None = None) -> RAGIndex:
        chunks = load_corpus(config.paths.corpus, config.chunk_words, config.chunk_overlap)
        return cls.from_chunks(chunks, backend, config, contextual)

    def new_reranker(self) -> FeatureReranker:
        return FeatureReranker(
            self.chunks,
            self.bm25,
            self.dense,
            C=self.config.reranker_c,
            feature_set=self.config.reranker_features,
            char_ngrams=self.config.char_ngrams,
        )

    def train_reranker(self, questions: Sequence[Question]) -> RAGIndex:
        depth = self.config.rerank_depth
        cands = [self.hybrid.search(q.question, depth) for q in questions]
        labels = [[int(h.chunk_idx in q.relevant) for h in c] for q, c in zip(questions, cands, strict=True)]
        self.reranker = self.new_reranker().fit([q.question for q in questions], cands, labels)
        return self

    def train_gate(self, questions: Sequence[Question], top: Mapping[str, Hit] | None = None) -> RAGIndex:
        """Fit the abstention gate.

        ``top`` maps each question id to the rank-1 hit the gate should learn from. Pass
        out-of-fold hits (as ``fit`` does) so the gate never learns from in-sample, overconfident
        reranker probabilities; without it, the current reranker is used.
        """
        X = []
        for q in questions:
            hit = top[q.id] if top is not None else self.retrieve(q.question, k=1)[0]
            X.append(query_features(self, q.question, hit.chunk_idx, hit.score))
        answerable = np.array([q.answerable for q in questions])
        self.gate = Abstainer(self.config.abstain_keep).fit(np.array(X), answerable)
        return self

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        hits = self.hybrid.search(query, self.config.rerank_depth)
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]

    def should_answer(self, query: str, hits: Sequence[Hit]) -> bool:
        if self.gate is None:
            return True
        return self.gate.should_answer(query_features(self, query, hits[0].chunk_idx, hits[0].score))

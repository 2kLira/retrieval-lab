"""Evaluation set loading and evaluation runs.

Relevance is defined by an evidence span, not a chunk id: a chunk is
relevant if it contains the exact fragment that answers the question. Labels
therefore survive any change to chunk size or overlap.

Questions with ``"evidence": null`` have no answer in the corpus. They are
excluded from ranking metrics and used to measure abstention instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .chunking import Chunk
from .metrics import METRICS
from .rerank import Reranker
from .retrievers import Hit
from .text import squash

__all__ = ["Question", "RunResult", "load_questions", "run_reranker_cv", "run_retriever", "score_rankings"]

SearchFn = Callable[[str, int], list[Hit]]


@dataclass
class Question:
    id: str
    question: str
    evidence: str | None
    relevant: set[int] = field(default_factory=set)

    @property
    def answerable(self) -> bool:
        return self.evidence is not None


def load_questions(path: Path, chunks: Sequence[Chunk], *, strict: bool = True) -> list[Question]:
    """Read the JSONL eval set and resolve each evidence span to the chunks containing it."""
    bodies = [squash(c.body) for c in chunks]
    questions = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        q = Question(row["id"], row["question"], row["evidence"])
        if q.evidence is not None:
            span = squash(q.evidence)
            q.relevant = {i for i, body in enumerate(bodies) if span in body}
            if strict and not q.relevant:
                raise ValueError(f"{path}:{n} {q.id}: evidence not found in any chunk: {q.evidence!r}")
        questions.append(q)
    return questions


@dataclass
class RunResult:
    name: str
    per_query: dict[str, NDArray[np.float32]]  # metric -> one value per answerable question
    rankings: dict[str, list[int]]
    top_score: dict[str, float] = field(default_factory=dict)  # qid -> confidence of rank 1

    def mean(self, metric: str) -> float:
        return float(self.per_query[metric].mean())

    def row(self) -> dict[str, str | float]:
        return {"system": self.name} | {m: round(self.mean(m), 4) for m in METRICS}


def score_rankings(
    name: str,
    questions: Sequence[Question],
    rankings: dict[str, list[int]],
    top_score: dict[str, float] | None = None,
) -> RunResult:
    answerable = [q for q in questions if q.answerable]
    per_query = {
        m: np.array([fn(rankings[q.id], q.relevant) for q in answerable], dtype=np.float32) for m, fn in METRICS.items()
    }
    return RunResult(name, per_query, rankings, top_score or {})


def run_retriever(name: str, search: SearchFn, questions: Sequence[Question], k: int = 10) -> RunResult:
    rankings: dict[str, list[int]] = {}
    top: dict[str, float] = {}
    for q in questions:
        hits = search(q.question, k)
        rankings[q.id] = [h.chunk_idx for h in hits]
        top[q.id] = hits[0].score if hits else 0.0
    return score_rankings(name, questions, rankings, top)


@dataclass
class CVResult:
    run: RunResult
    candidate_recall: float  # share of answerable questions with a relevant chunk among candidates
    weights: list[dict[str, float]]


def run_reranker_cv(
    name: str,
    first_stage: SearchFn,
    make_reranker: Callable[[], Reranker],
    questions: Sequence[Question],
    depth: int = 20,
    folds: int = 5,
    seed: int = 13,
) -> CVResult:
    """Retrieve ``depth`` candidates, then rerank them with question-level K-fold CV.

    Unanswerable questions join training as pure negatives, which teaches the
    reranker that a high probability should mean "this actually answers it".
    """
    cands = {q.id: first_stage(q.question, depth) for q in questions}
    answerable = [q for q in questions if q.answerable]
    ceiling = float(np.mean([any(h.chunk_idx in q.relevant for h in cands[q.id]) for q in answerable]))

    order = np.random.default_rng(seed).permutation(len(questions))
    rankings: dict[str, list[int]] = {}
    top: dict[str, float] = {}
    weights: list[dict[str, float]] = []
    for test_idx in np.array_split(order, folds):
        held_out = set(test_idx.tolist())
        train = [questions[i] for i in order if i not in held_out]
        reranker = make_reranker().fit(
            [q.question for q in train],
            [cands[q.id] for q in train],
            [[int(h.chunk_idx in q.relevant) for h in cands[q.id]] for q in train],
        )
        if hasattr(reranker, "weights"):
            weights.append(reranker.weights())
        for i in test_idx:
            q = questions[i]
            reranked = reranker.rerank(q.question, cands[q.id])
            rankings[q.id] = [h.chunk_idx for h in reranked]
            top[q.id] = reranked[0].score
    return CVResult(score_rankings(name, questions, rankings, top), ceiling, weights)

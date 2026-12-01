"""End-to-end behaviour of the assembled system."""

import numpy as np

from retrieval_lab import RAGIndex
from retrieval_lab.answer import answer, extractive_answer
from retrieval_lab.evaluate import Question, run_reranker_cv, run_retriever


def test_every_section_has_exactly_one_question(index: RAGIndex, questions: list[Question]) -> None:
    answerable = [q for q in questions if q.answerable]
    assert len(answerable) == len(index.chunks)
    assert set().union(*(q.relevant for q in answerable)) == set(range(len(index.chunks)))
    assert all(not q.relevant for q in questions if not q.answerable)


def test_reranked_retrieval_answers_a_paraphrase(trained: RAGIndex) -> None:
    top = trained.retrieve("¿Me reciben una chamarra con batería?", k=1)[0]
    assert trained.chunks[top.chunk_idx].heading == "Prendas que no aceptamos"


def test_gate_refuses_something_the_handbook_never_mentions(trained: RAGIndex) -> None:
    query = "¿Tienen sucursal en Monterrey?"
    assert not trained.should_answer(query, trained.retrieve(query))


def test_gate_answers_a_covered_question(trained: RAGIndex) -> None:
    query = "Se me cayó vino en una blusa de seda"
    assert trained.should_answer(query, trained.retrieve(query))


def test_extractive_answer_cites_its_chunk(trained: RAGIndex) -> None:
    hits = trained.retrieve("¿Aceptan cheques personales?", k=3)
    text = answer("¿Aceptan cheques personales?", [trained.chunks[h.chunk_idx] for h in hits])
    assert "cheques" in text
    assert text.endswith("]")
    assert extractive_answer("cheques", [trained.chunks[hits[0].chunk_idx]]) == text


def test_reranker_cv_never_scores_a_question_it_trained_on(index: RAGIndex, questions: list[Question]) -> None:
    seen: list[set[str]] = []

    class Spy:
        name = "spy"

        def __init__(self) -> None:
            self.trained_on: set[str] = set()
            self.delegate = index.new_reranker()

        def fit(self, queries, candidates, labels):  # type: ignore[no-untyped-def]
            self.trained_on = set(queries)
            seen.append(self.trained_on)
            self.delegate.fit(queries, candidates, labels)
            return self

        def rerank(self, query, candidates):  # type: ignore[no-untyped-def]
            assert query not in self.trained_on, "leak: scored a question seen in training"
            return self.delegate.rerank(query, candidates)

    run_reranker_cv("spy", index.hybrid.search, Spy, questions)
    assert len(seen) == 5


def test_hybrid_is_at_least_as_good_as_bm25_on_recall(index: RAGIndex, questions: list[Question]) -> None:
    bm25 = run_retriever("bm25", index.bm25.search, questions).mean("recall@5")
    hybrid = run_retriever("hybrid", index.hybrid.search, questions).mean("recall@5")
    assert hybrid >= bm25


def test_retrieval_is_deterministic(index: RAGIndex) -> None:
    a = index.hybrid.search("plazo para reclamar un daño", 10)
    b = index.hybrid.search("plazo para reclamar un daño", 10)
    assert a == b
    assert np.all(np.diff([h.score for h in a]) <= 0)


def test_answer_needs_context() -> None:
    import pytest

    with pytest.raises(ValueError, match="at least one chunk"):
        answer("hola", [])

"""The evaluation protocol: dev and test stay apart, and nothing trains on its own question."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from retrieval_lab import DEFAULT, Config, load_corpus, load_questions
from retrieval_lab import crossfit as crossfit_module
from retrieval_lab.chunking import Chunk, expand_chunks
from retrieval_lab.crossfit import assign_folds, cross_fit
from retrieval_lab.evaluate import Question
from retrieval_lab.text import tokenize
from retrieval_lab.tune import Trial, select


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return load_corpus(DEFAULT.paths.corpus)


@pytest.fixture(scope="module")
def dev(chunks: list[Chunk]) -> list[Question]:
    return load_questions(DEFAULT.paths.dev_questions, chunks)


@pytest.fixture(scope="module")
def test_set(chunks: list[Chunk]) -> list[Question]:
    return load_questions(DEFAULT.paths.questions, chunks)


def _overlap(questions: list[Question], chunks: list[Chunk]) -> float:
    shares = []
    for q in questions:
        if q.answerable:
            terms = set(tokenize(q.question))
            answer = set(tokenize(chunks[next(iter(q.relevant))].index_text()))
            shares.append(len(terms & answer) / max(1, len(terms)))
    return float(np.mean(shares))


def test_dev_and_test_share_nothing(dev: list[Question], test_set: list[Question]) -> None:
    assert not {q.question for q in dev} & {q.question for q in test_set}
    assert not {q.evidence for q in dev if q.evidence} & {q.evidence for q in test_set if q.evidence}


def test_dev_covers_every_section_once(dev: list[Question], chunks: list[Chunk]) -> None:
    answerable = [q for q in dev if q.answerable]
    assert all(len(q.relevant) == 1 for q in answerable)
    assert set().union(*(q.relevant for q in answerable)) == set(range(len(chunks)))


def test_dev_is_not_lexically_easier_than_test(
    dev: list[Question], test_set: list[Question], chunks: list[Chunk]
) -> None:
    """The first dev set was: 50% of its query words appeared in the answer vs 39% for test,
    and a reranker trained on it learned to trust word overlap that test questions do not have."""
    assert _overlap(dev, chunks) <= _overlap(test_set, chunks) + 0.02


def test_expansion_is_indexed_but_never_shown(chunks: list[Chunk]) -> None:
    expanded = expand_chunks(chunks, [("¿me lo dejan planchadito?", {0})])
    assert expanded[0].body == chunks[0].body
    assert "planchadito" in expanded[0].index_text()
    assert expanded[1] == chunks[1]


def test_cross_fit_never_indexes_a_question_with_itself(
    chunks: list[Chunk], dev: list[Question], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexed_with: list[set[str]] = []
    original = crossfit_module.expanded_index

    def spy(chunks_, questions, config, backend="offline"):  # type: ignore[no-untyped-def]
        indexed_with.append({q.id for q in questions})
        return original(chunks_, questions, config, backend)

    monkeypatch.setattr(crossfit_module, "expanded_index", spy)
    config = replace(DEFAULT, doc_expansion=True)
    result = cross_fit(chunks, dev, config)

    assert len(indexed_with) == config.cv_folds
    held_out_per_fold = [{q.id for q in dev} - ids for ids in indexed_with]
    assert set().union(*held_out_per_fold) == {q.id for q in dev}, "every question is held out exactly once"
    assert all(not a & b for i, a in enumerate(held_out_per_fold) for b in held_out_per_fold[i + 1 :])
    assert len(result.gate_labels) == len(dev)


def test_config_overrides_round_trip_through_json(tmp_path: Path) -> None:
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps({"overrides": {"fusion_weights": [1.0, 2.0], "doc_expansion": True}}))
    config = replace(DEFAULT, paths=replace(DEFAULT.paths, tuned=path)).tuned()
    assert config.fusion_weights == (1.0, 2.0)
    assert config.doc_expansion is True
    with pytest.raises(KeyError, match="unknown"):
        DEFAULT.with_overrides({"not_a_field": 1})


def test_missing_tuned_file_means_defaults(tmp_path: Path) -> None:
    config = replace(DEFAULT, paths=replace(DEFAULT.paths, tuned=tmp_path / "absent.json"))
    assert config.tuned() == config


def test_selection_prefers_fewer_changes_within_the_tie_band() -> None:
    base = {k: getattr(DEFAULT, k) for k in ("reranker_c", "rerank_depth")}
    trials = [
        Trial(base | {"reranker_c": 3.0, "rerank_depth": 30}, 0.700, 0.9, 0.6),
        Trial(base | {"reranker_c": 3.0}, 0.697, 0.9, 0.6),
        Trial(base, 0.690, 0.9, 0.6),
    ]
    assert select(trials) is trials[1]


def test_config_is_hashable_and_frozen() -> None:
    config: Config = DEFAULT
    with pytest.raises(AttributeError):
        config.rrf_k = 1  # type: ignore[misc]


def test_folds_keep_sibling_questions_apart(dev: list[Question]) -> None:
    folds = assign_folds(dev, 5, 13)
    assert sorted(i for f in folds for i in f) == list(range(len(dev)))
    for fold in folds:
        sections = [frozenset(dev[i].relevant) for i in fold if dev[i].answerable]
        assert len(sections) == len(set(sections)), "two questions about one section share a fold"
    assert all(any(not dev[i].answerable for i in f) for f in folds), "every fold needs unanswerable questions"


def test_search_never_reads_the_test_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from retrieval_lab import tune

    opened: list[Path] = []
    original = tune.load_questions

    def spy(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(tune, "load_questions", spy)
    monkeypatch.setattr(tune, "SEARCH_SPACE", {"reranker_c": [1.0, 3.0], "rerank_depth": [20]})
    base = replace(DEFAULT, paths=replace(DEFAULT.paths, tuned=tmp_path / "tuned.json"))
    result = tune.search(base, verbose=False)

    assert opened == [DEFAULT.paths.dev_questions]
    assert DEFAULT.paths.questions not in opened
    written = json.loads((tmp_path / "tuned.json").read_text())
    assert written["searched"] == 2
    assert set(written["overrides"]) <= {"reranker_c"}
    assert result["winner_dev"]["mrr@10"] >= result["default_dev"]["mrr@10"] - tune.TIE

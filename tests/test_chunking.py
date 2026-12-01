from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from retrieval_lab import DEFAULT, load_corpus, load_questions
from retrieval_lab.chunking import _windows, chunk_markdown


def test_corpus_shape() -> None:
    chunks = load_corpus(DEFAULT.paths.corpus)
    assert len(chunks) == 73
    assert len({c.id for c in chunks}) == len(chunks), "chunk ids must be unique"
    assert all(" > " in c.breadcrumb for c in chunks)


def test_contextual_header_is_prepended() -> None:
    chunk = load_corpus(DEFAULT.paths.corpus)[0]
    assert chunk.index_text(contextual=True).startswith(chunk.breadcrumb)
    assert chunk.index_text(contextual=False) == chunk.body


def test_overlap_must_be_smaller_than_window(tmp_path: Path) -> None:
    doc = tmp_path / "x.md"
    doc.write_text("# T\n\n## S\nuno dos tres\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        chunk_markdown(doc, max_words=10, overlap=10)


def test_missing_corpus_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


@given(
    n_words=st.integers(min_value=0, max_value=400),
    size=st.integers(min_value=2, max_value=80),
    overlap_share=st.floats(min_value=0, max_value=0.9),
)
def test_windows_cover_every_word_and_respect_size(n_words: int, size: int, overlap_share: float) -> None:
    words = [f"w{i}" for i in range(n_words)]
    overlap = min(size - 1, int(size * overlap_share))
    windows = list(_windows(words, size, overlap))
    assert all(len(w) <= size for w in windows)
    assert {w for win in windows for w in win} == set(words)


@pytest.mark.parametrize("size", [30, 45, 60, 90, 150])
def test_evidence_spans_survive_any_chunk_size(size: int) -> None:
    """The reason labels are spans and not chunk ids."""
    chunks = load_corpus(DEFAULT.paths.corpus, max_words=size, overlap=size // 4)
    questions = load_questions(DEFAULT.paths.questions, chunks, strict=False)
    assert all(q.relevant for q in questions if q.answerable)

"""Heading-aware chunking for markdown documents.

Each chunk remembers where it came from (``doc title > section heading``).
That breadcrumb can be prepended to the indexed text, a cheap form of
contextual retrieval; the benchmark measures whether it helps.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["Chunk", "chunk_markdown", "expand_chunks", "load_corpus"]

_TITLE_RE = re.compile(r"^# (.+)$", flags=re.MULTILINE)
_SECTION_RE = re.compile(r"^## ", flags=re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    doc: str
    title: str
    heading: str
    body: str
    expansion: str = ""  # past user questions this chunk answered; indexed, never shown

    @property
    def breadcrumb(self) -> str:
        return f"{self.title} > {self.heading}"

    def index_text(self, contextual: bool = True) -> str:
        parts = [self.breadcrumb] if contextual else []
        parts.append(self.body)
        if self.expansion:
            parts.append(self.expansion)
        return "\n".join(parts)


def expand_chunks(chunks: Sequence[Chunk], questions: Iterable[tuple[str, Iterable[int]]]) -> list[Chunk]:
    """Document expansion (doc2query style): append to each chunk the questions it is known to answer.

    In production these come from logged user questions; here, from the dev set. The text is added
    to what gets indexed, so the index learns how people actually phrase things, while answers and
    the demo keep showing the original body.
    """
    extra: dict[int, list[str]] = {}
    for text, relevant in questions:
        for i in relevant:
            extra.setdefault(i, []).append(text)
    return [replace(c, expansion=" ".join(extra[i])) if i in extra else c for i, c in enumerate(chunks)]


def _windows(words: list[str], size: int, overlap: int) -> Iterator[list[str]]:
    if len(words) <= size:
        yield words
        return
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        yield words[start : start + size]
        if start + size >= len(words):
            return


def chunk_markdown(path: Path, max_words: int = 120, overlap: int = 25) -> list[Chunk]:
    if overlap >= max_words:
        raise ValueError(f"overlap ({overlap}) must be smaller than max_words ({max_words})")
    text = path.read_text(encoding="utf-8")
    title_match = _TITLE_RE.search(text)
    title = title_match.group(1).strip() if title_match else path.stem

    chunks: list[Chunk] = []
    for s_idx, section in enumerate(_SECTION_RE.split(text)[1:]):
        heading, _, body = section.partition("\n")
        for w_idx, window in enumerate(_windows(body.split(), max_words, overlap)):
            chunks.append(
                Chunk(
                    id=f"{path.stem}#{s_idx:02d}.{w_idx}",
                    doc=path.stem,
                    title=title,
                    heading=heading.strip(),
                    body=" ".join(window),
                )
            )
    return chunks


def load_corpus(corpus_dir: Path, max_words: int = 120, overlap: int = 25) -> list[Chunk]:
    paths = sorted(Path(corpus_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no markdown files in {corpus_dir}")
    return [c for p in paths for c in chunk_markdown(p, max_words, overlap)]

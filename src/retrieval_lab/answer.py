"""Generation: answer from retrieved chunks, with citations.

With ``ANTHROPIC_API_KEY`` set, an LLM writes the answer and must cite chunk
ids. Without it an extractive fallback returns the best matching sentence,
so the whole pipeline runs end to end on any machine.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from .chunking import Chunk
from .text import split_sentences, tokenize

__all__ = ["DEFAULT_MODEL", "answer", "extractive_answer"]

DEFAULT_MODEL = "claude-haiku-5-5"

PROMPT = """Responde en español usando SOLO los fragmentos de abajo.
Cita cada afirmación con el id del fragmento entre corchetes, por ejemplo [02-precios-y-pagos#00.0].
Si los fragmentos no contienen la respuesta, di que no está en la documentación.

{context}

Pregunta: {question}"""


def extractive_answer(question: str, chunks: Sequence[Chunk]) -> str:
    """The single sentence with the highest query term coverage, with its chunk id."""
    q = set(tokenize(question))
    best = max(
        ((len(q & set(tokenize(s))) / (len(q) or 1), s, c.id) for c in chunks for s in split_sentences(c.body)),
        key=lambda t: t[0],
    )
    return f"{best[1]} [{best[2]}]"


def _llm_answer(question: str, chunks: Sequence[Chunk]) -> str:  # pragma: no cover - needs an API key and network
    import anthropic  # optional dependency: pip install -e ".[llm]"

    context = "\n\n".join(f"[{c.id}] {c.breadcrumb}\n{c.body}" for c in chunks)
    message = anthropic.Anthropic().messages.create(
        model=os.getenv("RAG_MODEL", DEFAULT_MODEL),
        max_tokens=400,
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
    )
    block = message.content[0]
    return block.text if hasattr(block, "text") else str(block)


def answer(question: str, chunks: Sequence[Chunk]) -> str:
    """LLM answer with citations when ``ANTHROPIC_API_KEY`` is set, extractive otherwise."""
    if not chunks:
        raise ValueError("answer() needs at least one chunk")
    if os.getenv("ANTHROPIC_API_KEY"):
        return _llm_answer(question, chunks)
    return extractive_answer(question, chunks)

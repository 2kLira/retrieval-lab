"""Spanish-aware text normalization shared by every retriever.

Deliberately small: accent folding, a stopword list and a light suffix
stemmer. Good enough for BM25 over operational docs and fully inspectable,
which matters more here than the last point of accuracy. The browser port
in docs/rag.js mirrors this file exactly.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["STOPWORDS", "SUFFIXES", "fold", "split_sentences", "squash", "stem", "tokenize"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS: frozenset[str] = frozenset(
    """
    a al algo algun alguna algunas alguno algunos ante antes aqui asi aun
    cada como con contra cual cuales cuando cuanto cuanta cuantos cuantas
    de del desde donde dos e el ella ellas ellos en entre era es esa esas
    ese eso esos esta estan estar este esto estos fue fueron ha hay hace
    hacen hasta la las le les lo los mas me mi mis mucho muy nada ni no
    nos o otra otro otros para pero poco por porque puede pueden puedo que
    quien se ser si sin sobre son su sus tambien te tengo tiene tienen
    todo todos tu un una unas uno unos y ya yo va van hago
    """.split()
)

# Longest first, so "aciones" wins over "es".
SUFFIXES: list[str] = sorted(
    """
    amientos imientos amiento imiento aciones uciones adoras adores ancias
    encias mente ables ibles istas osas osos ante ador ando iendo idas idos
    adas ados cion sion ible able ista ivo iva osa oso ica ico ida ido ada
    ado ar er ir as es os a e o s
    """.split(),
    key=len,
    reverse=True,
)

_MIN_STEM = 4


def fold(text: str) -> str:
    """Lowercase and strip accents: ``'Prendas Délicadas'`` becomes ``'prendas delicadas'``."""
    # Decompose before lowercasing: compatibility forms like "𝔍" only become "J" after NFKD.
    decomposed = unicodedata.normalize("NFKD", text).lower()
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def stem(token: str) -> str:
    """Strip the longest known suffix while keeping at least four characters."""
    if token.isdigit() or len(token) <= _MIN_STEM:
        return token
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_STEM:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, drop_stopwords: bool = True, stemmed: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(fold(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemmed:
        tokens = [stem(t) for t in tokens]
    return tokens


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text) if s.strip()]


def squash(text: str) -> str:
    """Normalization used to match evidence spans against chunk text."""
    return re.sub(r"\s+", " ", fold(text)).strip()

"""Embedding backends behind one protocol.

``LSAEmbedder`` runs anywhere with numpy and scikit-learn and downloads
nothing: char n-gram TF-IDF projected with truncated SVD. It is the
reproducible baseline used by CI, the committed results and the browser demo.

``SentenceTransformerEmbedder`` is the production path. The default model is
multilingual because the corpus is Spanish; an English-only model would
quietly lose recall without raising any error.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import fold

__all__ = ["Embedder", "LSAEmbedder", "SentenceTransformerEmbedder"]

Matrix = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    name: str

    def fit(self, passages: Sequence[str]) -> Embedder: ...
    def embed_passages(self, passages: Sequence[str]) -> Matrix: ...
    def embed_query(self, query: str) -> Matrix: ...


def l2_normalize(x: NDArray[np.floating]) -> Matrix:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.asarray(x / np.clip(norms, 1e-12, None), dtype=np.float32)


class LSAEmbedder:
    """Char 3-5 gram TF-IDF, compressed with truncated SVD, L2 normalized."""

    def __init__(self, dims: int = 128, seed: int = 7, ngrams: tuple[int, int] = (3, 5)) -> None:
        self.dims = dims
        self.seed = seed
        self.ngrams = ngrams
        self.name = f"lsa-char-{dims}d"
        self.vectorizer: TfidfVectorizer | None = None
        self.projection: TruncatedSVD | None = None

    def fit(self, passages: Sequence[str]) -> LSAEmbedder:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=self.ngrams, preprocessor=fold, sublinear_tf=True
        )
        X = self.vectorizer.fit_transform(passages)
        k = min(self.dims, X.shape[0] - 1, X.shape[1] - 1)
        self.projection = TruncatedSVD(n_components=k, random_state=self.seed).fit(X)
        return self

    def _project(self, texts: Sequence[str]) -> Matrix:
        if self.vectorizer is None or self.projection is None:
            raise RuntimeError("LSAEmbedder.fit must be called before embedding")
        return l2_normalize(self.projection.transform(self.vectorizer.transform(texts)))

    def embed_passages(self, passages: Sequence[str]) -> Matrix:
        return self._project(passages)

    def embed_query(self, query: str) -> Matrix:
        return np.asarray(self._project([query])[0], dtype=np.float32)


class SentenceTransformerEmbedder:  # pragma: no cover - needs model downloads, exercised by `eval --backend hf`
    """Pretrained bi-encoder. E5 models expect ``query:`` / ``passage:`` prefixes."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError('the "hf" backend needs: pip install -e ".[hf]"') from exc
        self.model_name = model
        self.name = model.rsplit("/", 1)[-1]
        self._model = SentenceTransformer(model)
        self._e5 = "e5" in model.lower()

    def fit(self, passages: Sequence[str]) -> SentenceTransformerEmbedder:
        return self

    def embed_passages(self, passages: Sequence[str]) -> Matrix:
        texts = [f"passage: {p}" for p in passages] if self._e5 else list(passages)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def embed_query(self, query: str) -> Matrix:
        text = f"query: {query}" if self._e5 else query
        return np.asarray(self._model.encode([text], normalize_embeddings=True)[0], dtype=np.float32)

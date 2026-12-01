"""Export the trained offline pipeline so it runs in a browser.

Writes ``docs/model.js`` (every weight docs/rag.js needs) and
``tests/fixtures/web_parity.json`` (what Python returns for each eval
question), so CI can prove the browser port ranks the same way.

The char n-gram SVD projection is the only large tensor. It ships as int16
with one scale per component: half the size of float32, and accurate enough
that the parity test holds without tie tolerance on almost every question.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from .abstain import query_features
from .config import DEFAULT, Config
from .crossfit import fit_final
from .embeddings import LSAEmbedder
from .evaluate import load_questions
from .text import STOPWORDS, SUFFIXES

__all__ = ["export", "quantize"]

FORMAT_VERSION = 1


def _b64(a: NDArray[Any]) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def quantize(m: NDArray[np.floating], bits: int = 16) -> tuple[NDArray[np.signedinteger[Any]], NDArray[np.float32]]:
    """Symmetric per-row integer quantization. Returns the codes and one scale per row.

    16 bits, not 8: with int8 a cosine difference of 0.001 between two candidates could flip their
    order in the browser, and the rank-based reranker features turn that flip into a different answer.
    """
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    levels = 2 ** (bits - 1) - 1
    scale = (np.abs(m).max(axis=1) / levels).astype(np.float32)
    scale[scale == 0] = 1.0
    dtype = np.int8 if bits == 8 else np.int16
    return np.round(m / scale[:, None]).astype(dtype), scale


def _linear(pipe: Pipeline) -> dict[str, Any]:
    scaler, lr = pipe[0], pipe[-1]
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
    }


def export(config: Config | None = None) -> dict[str, Any]:
    """Export exactly the system the benchmark scores: tuned on dev, trained on dev."""
    config = config or DEFAULT.tuned()
    system = fit_final(config)
    index = system.index
    questions = load_questions(config.paths.questions, index.chunks)  # test set: only for parity fixtures
    assert index.reranker is not None
    assert index.gate is not None

    emb = index.dense.embedder
    if not isinstance(emb, LSAEmbedder) or emb.vectorizer is None or emb.projection is None:
        raise TypeError("only the fitted offline LSA embedder can be exported")
    codes, scales = quantize(emb.projection.components_.astype(np.float32), bits=16)
    vocab = sorted(emb.vectorizer.vocabulary_, key=emb.vectorizer.vocabulary_.get)

    model = {
        "version": FORMAT_VERSION,
        "chunks": [
            {"id": c.id, "title": c.title, "heading": c.heading, "body": c.body, "expansion": c.expansion}
            for c in index.chunks
        ],
        "text": {"stopwords": sorted(STOPWORDS), "suffixes": SUFFIXES},
        "bm25": {
            "k1": index.bm25.k1,
            "b": index.bm25.b,
            "avgdl": index.bm25.avgdl,
            "idf": index.bm25.idf,
            "tf": [dict(t) for t in index.bm25.tf],
            "lens": index.bm25.lengths.tolist(),
        },
        "dense": {
            "vocab": vocab,
            "idf": _b64(emb.vectorizer.idf_.astype(np.float32)),
            "ngrams": list(emb.ngrams),
            "dims": int(codes.shape[0]),
            "comp_q16": _b64(codes),
            "comp_scale": scales.tolist(),
            "matrix": _b64(index.dense.matrix.astype(np.float32)),
        },
        "fusion": {
            "depth": config.fusion_depth,
            "rrf_k": config.rrf_k,
            "weights": list(config.fusion_weights),
            "rerank_depth": config.rerank_depth,
        },
        "reranker": _linear(index.reranker.model) | {"features": index.reranker.feature_set},
        "gate": _linear(index.gate.model) | {"threshold": index.gate.threshold},
    }
    config.paths.docs.mkdir(parents=True, exist_ok=True)
    model_path: Path = config.paths.docs / "model.js"
    model_path.write_text(
        "window.MODEL = " + json.dumps(model, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8"
    )

    fixtures = []
    for q in questions:
        hits = index.retrieve(q.question, k=5)
        fixtures.append(
            {
                "id": q.id,
                "question": q.question,
                "top5": [index.chunks[h.chunk_idx].id for h in hits],
                "answer": index.should_answer(q.question, hits),
                "gate_features": query_features(index, q.question, hits[0].chunk_idx, hits[0].score),
            }
        )
    config.paths.fixtures.mkdir(parents=True, exist_ok=True)
    (config.paths.fixtures / "web_parity.json").write_text(
        json.dumps(fixtures, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return {"model_kb": round(model_path.stat().st_size / 1024), "questions": len(fixtures)}

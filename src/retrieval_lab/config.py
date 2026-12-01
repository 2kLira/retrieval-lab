"""Every tunable number in the pipeline, in one place.

Values are textbook defaults or were fixed before looking at test results.
Nothing here was tuned against the evaluation set; see docs/DESIGN.md.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    corpus: Path = REPO_ROOT / "data" / "corpus"
    questions: Path = REPO_ROOT / "data" / "eval" / "questions.jsonl"  # test set: scored once, never tuned on
    dev_questions: Path = REPO_ROOT / "data" / "eval" / "dev.jsonl"  # training and tuning only
    tuned: Path = REPO_ROOT / "configs" / "tuned.json"
    results: Path = REPO_ROOT / "results"
    docs: Path = REPO_ROOT / "docs"
    fixtures: Path = REPO_ROOT / "tests" / "fixtures"


@dataclass(frozen=True)
class Config:
    # chunking
    chunk_words: int = 120
    chunk_overlap: int = 25
    contextual_headers: bool = True

    # BM25 (Robertson & Zaragoza defaults)
    bm25_k1: float = 1.4
    bm25_b: float = 0.75

    # pseudo relevance feedback
    prf_docs: int = 3
    prf_terms: int = 8
    prf_weight: float = 0.3

    # offline embeddings
    lsa_dims: int = 128
    char_ngrams: tuple[int, int] = (3, 5)
    seed: int = 7

    # fusion and reranking
    fusion_depth: int = 50
    rrf_k: int = 60  # Cormack et al. 2009
    fusion_weights: tuple[float, float] = (1.0, 1.0)  # (bm25, dense)
    rerank_depth: int = 20
    reranker_c: float = 1.0
    reranker_features: str = "base"  # "base" or "extended"

    # document expansion with dev questions (doc2query style), cross-fitted during training
    doc_expansion: bool = False

    # evaluation
    cv_folds: int = 5
    cv_seed: int = 13
    bootstrap_samples: int = 5000

    # abstention: share of answerable questions the gate promises to keep
    abstain_keep: float = 0.8

    paths: Paths = field(default_factory=Paths)

    def with_overrides(self, overrides: Mapping[str, Any]) -> Config:
        """A copy with some fields replaced. Lists from JSON become tuples."""
        unknown = set(overrides) - {f.name for f in fields(self)}
        if unknown:
            raise KeyError(f"unknown config fields: {sorted(unknown)}")
        clean: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()}
        return replace(self, **clean)

    def tuned(self) -> Config:
        """The default config plus the overrides chosen on the dev set (configs/tuned.json)."""
        path = self.paths.tuned
        if not path.exists():
            return self
        return self.with_overrides(json.loads(path.read_text(encoding="utf-8"))["overrides"])


DEFAULT = Config()

"""Shared fixtures. The index takes about a second to build, so it is built once per session."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import settings

from retrieval_lab import DEFAULT, Config, RAGIndex, load_questions
from retrieval_lab.benchmark import Benchmark, run_benchmark
from retrieval_lab.config import Paths
from retrieval_lab.crossfit import train_final
from retrieval_lab.evaluate import Question

settings.register_profile("dev", deadline=None, max_examples=100)
settings.register_profile("ci", deadline=None, max_examples=400, print_blob=True)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(scope="session")
def index() -> RAGIndex:
    return RAGIndex.build("offline")


@pytest.fixture(scope="session")
def questions(index: RAGIndex) -> list[Question]:
    return load_questions(DEFAULT.paths.questions, index.chunks)


@pytest.fixture(scope="session")
def trained() -> RAGIndex:
    """The shipped system: tuned and trained on the dev set only."""
    return train_final(DEFAULT.tuned())


@pytest.fixture(scope="session")
def bench() -> Benchmark:
    """The full benchmark minus the chunk sweep (~5 s), shared by every test that needs a report."""
    return run_benchmark("offline", sweep=False)


@pytest.fixture
def tmp_config(tmp_path: Path) -> Config:
    """Default data, but every output redirected into a temporary directory."""
    return replace(
        DEFAULT,
        paths=Paths(results=tmp_path / "results", docs=tmp_path / "docs", fixtures=tmp_path / "fixtures"),
    )

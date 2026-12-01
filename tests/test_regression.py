"""Freezes the headline numbers.

Any change to tokenization, scoring, fusion or training that moves a metric
fails here, so it has to be a deliberate decision: rerun the benchmark,
explain the change, update tests/fixtures/expected_metrics.json.
"""

import json

import pytest

from retrieval_lab import DEFAULT
from retrieval_lab.benchmark import Benchmark

TOLERANCE = 1e-3


@pytest.mark.slow
def test_benchmark_matches_frozen_metrics(bench: Benchmark) -> None:
    expected = json.loads((DEFAULT.paths.fixtures / "expected_metrics.json").read_text(encoding="utf-8"))
    report = bench.report
    actual = {r["system"]: r for r in report["runs"]}
    for system, metrics in expected["runs"].items():
        for name, value in metrics.items():
            assert actual[system][name] == pytest.approx(value, abs=TOLERANCE), f"{system} {name}"
    assert report["candidate_recall"] == pytest.approx(expected["candidate_recall"], abs=TOLERANCE)

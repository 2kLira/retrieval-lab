import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from retrieval_lab.metrics import hit_at, ndcg_at, reciprocal_rank
from retrieval_lab.stats import auroc, bootstrap_ci, paired_bootstrap

rankings = st.lists(st.integers(0, 50), min_size=1, max_size=20, unique=True)
relevant_sets = st.sets(st.integers(0, 50), min_size=1, max_size=5)


def test_metrics_on_known_cases() -> None:
    assert hit_at([3, 1, 2], {2}, 3) == 1.0
    assert hit_at([3, 1, 2], {2}, 2) == 0.0
    assert reciprocal_rank([3, 1, 2], {1}) == 0.5
    assert ndcg_at([2], {2}) == 1.0
    assert ndcg_at([], {2}) == 0.0


@given(rankings, relevant_sets, st.integers(1, 20))
def test_hit_at_is_monotone_in_k(ranked: list[int], relevant: set[int], k: int) -> None:
    assert hit_at(ranked, relevant, k) <= hit_at(ranked, relevant, k + 1)


@given(rankings, relevant_sets)
def test_scores_are_bounded(ranked: list[int], relevant: set[int]) -> None:
    assert 0.0 <= reciprocal_rank(ranked, relevant) <= 1.0
    assert 0.0 <= ndcg_at(ranked, relevant) <= 1.0 + 1e-9


@given(rankings, relevant_sets)
def test_mrr_never_exceeds_hit_at_10(ranked: list[int], relevant: set[int]) -> None:
    assert reciprocal_rank(ranked, relevant, 10) <= hit_at(ranked, relevant, 10)


@given(st.lists(st.floats(0, 1), min_size=1, max_size=30), st.lists(st.floats(0, 1), min_size=1, max_size=30))
def test_auroc_is_antisymmetric(pos: list[float], neg: list[float]) -> None:
    assert auroc(pos, neg) + auroc(neg, pos) == pytest.approx(1.0)


def test_auroc_extremes() -> None:
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1, 2], [3, 4]) == 0.0
    with pytest.raises(ValueError, match="at least one"):
        auroc([], [1.0])


def test_paired_bootstrap_detects_a_clear_win() -> None:
    a, b = np.ones(50), np.r_[np.ones(25), np.zeros(25)]
    result = paired_bootstrap(a, b)
    assert result.diff == 0.5
    assert result.ci[0] > 0
    assert result.p < 0.01


@given(st.lists(st.sampled_from([0.0, 1.0]), min_size=2, max_size=60))
def test_identical_systems_are_never_significant(values: list[float]) -> None:
    result = paired_bootstrap(values, values, n=200)
    assert result.diff == 0
    assert result.p == 1.0


@given(st.lists(st.floats(0, 1), min_size=2, max_size=60))
def test_bootstrap_ci_contains_the_mean(values: list[float]) -> None:
    lo, hi = bootstrap_ci(values, n=300)
    assert lo - 1e-9 <= float(np.mean(values)) <= hi + 1e-9

"""Uncertainty for small evaluation sets.

With 73 questions one question is worth 1.4 points of any metric, so a
difference between two systems means nothing without an interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["PairedResult", "auroc", "bootstrap_ci", "paired_bootstrap"]


def _resampled_means(values: NDArray[np.floating], n: int, seed: int) -> NDArray[np.floating]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_ci(values: ArrayLike, n: int = 5000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    means = _resampled_means(np.asarray(values, dtype=np.float64), n, seed)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


@dataclass(frozen=True)
class PairedResult:
    diff: float
    ci: tuple[float, float]
    p: float

    def as_dict(self) -> dict[str, object]:
        return {"diff": self.diff, "ci": list(self.ci), "p": self.p}


def paired_bootstrap(a: ArrayLike, b: ArrayLike, n: int = 5000, seed: int = 0) -> PairedResult:
    """Mean of ``a - b`` resampled over the same questions, with a two-sided p value.

    Both systems answered identical questions, so resampling per-question
    differences has far less noise than comparing two independent intervals.
    Exact-zero resamples are split between tails so they cannot inflate both.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    means = _resampled_means(d, n, seed)
    lo, hi = np.quantile(means, [0.025, 0.975])
    ties = 0.5 * float((means == 0).mean())
    p = 2 * min(float((means < 0).mean()) + ties, float((means > 0).mean()) + ties)
    return PairedResult(float(d.mean()), (float(lo), float(hi)), min(1.0, p))


def auroc(positive: Sequence[float] | ArrayLike, negative: Sequence[float] | ArrayLike) -> float:
    """Probability that a random positive outscores a random negative (ties count half)."""
    pos, neg = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    if not len(pos) or not len(neg):
        raise ValueError("auroc needs at least one positive and one negative")
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))

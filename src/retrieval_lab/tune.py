"""Hyperparameter search on the dev set only.

The test set (data/eval/questions.jsonl) is never loaded here. Every
candidate config is scored by 5-fold cross validation on the dev set, and
the selection rule is fixed in advance:

1. highest out-of-fold MRR@10 on dev (it rewards putting the answer first);
2. among configs within ``TIE`` of the best, the one that changes the fewest
   defaults, because a smaller change is less likely to be fitting noise.

The winner is written to configs/tuned.json, which the benchmark then
evaluates on the test set exactly once.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .chunking import Chunk, load_corpus
from .config import DEFAULT, Config
from .crossfit import cross_fit
from .evaluate import Question, load_questions

__all__ = ["SEARCH_SPACE", "TIE", "candidates", "score", "search"]

TIE = 0.005
OBJECTIVE = "mrr@10"

SEARCH_SPACE: dict[str, list[Any]] = {
    "doc_expansion": [False, True],
    "fusion_weights": [(1.0, 1.0), (1.0, 1.5), (1.0, 2.0), (1.5, 1.0)],
    "reranker_features": ["base", "extended"],
    "reranker_c": [0.3, 1.0, 3.0],
    "rerank_depth": [20, 30],
}


@dataclass(frozen=True)
class Trial:
    overrides: dict[str, Any]
    dev_score: float
    dev_recall5: float
    dev_hit1: float

    @property
    def n_changes(self) -> int:
        return sum(getattr(DEFAULT, k) != v for k, v in self.overrides.items())


def candidates(space: dict[str, list[Any]] | None = None) -> Iterator[dict[str, Any]]:
    space = SEARCH_SPACE if space is None else space  # looked up at call time, so it can be swapped in tests
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values, strict=True))


def score(config: Config, chunks: list[Chunk], dev: list[Question]) -> Trial:
    """Out-of-fold dev metrics, cross-fitted so document expansion never sees its own question."""
    run = cross_fit(chunks, dev, config).run
    overrides = {k: getattr(config, k) for k in SEARCH_SPACE}
    return Trial(overrides, run.mean(OBJECTIVE), run.mean("recall@5"), run.mean("hit@1"))


def select(trials: list[Trial]) -> Trial:
    best = max(t.dev_score for t in trials)
    contenders = [t for t in trials if t.dev_score >= best - TIE]
    return min(contenders, key=lambda t: (t.n_changes, -t.dev_score))


def search(base: Config = DEFAULT, *, verbose: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    chunks = load_corpus(base.paths.corpus, base.chunk_words, base.chunk_overlap)
    dev = load_questions(base.paths.dev_questions, chunks)
    trials: list[Trial] = []
    for overrides in candidates():
        trials.append(score(base.with_overrides(overrides), chunks, dev))
        if verbose and len(trials) % 24 == 0:
            print(f"  {len(trials)} configs scored", flush=True)

    default = next(t for t in trials if t.n_changes == 0)
    winner = select(trials)
    leaderboard = sorted(trials, key=lambda t: -t.dev_score)[:10]
    result = {
        "objective": f"{OBJECTIVE}, 5-fold CV on the dev set; ties within {TIE} go to fewer changed defaults",
        "searched": len(trials),
        "seconds": round(time.perf_counter() - started, 1),
        "default_dev": {"mrr@10": round(default.dev_score, 4), "recall@5": round(default.dev_recall5, 4),
                        "hit@1": round(default.dev_hit1, 4)},
        "winner_dev": {"mrr@10": round(winner.dev_score, 4), "recall@5": round(winner.dev_recall5, 4),
                       "hit@1": round(winner.dev_hit1, 4)},
        "overrides": {k: v for k, v in winner.overrides.items() if getattr(DEFAULT, k) != v},
        "leaderboard": [
            {"dev_mrr@10": round(t.dev_score, 4), "changes": t.n_changes, **t.overrides} for t in leaderboard
        ],
    }  # fmt: skip
    base.paths.tuned.parent.mkdir(parents=True, exist_ok=True)
    base.paths.tuned.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

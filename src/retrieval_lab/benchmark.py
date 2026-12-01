"""Every experiment in one run.

Protocol:

* **Ablations** (BM25 through "Hybrid + LTR, CV on test") use default settings. The one
  that trains, the reranker, is scored with question-level cross validation on the test set.
* **The final system** uses settings chosen on the dev set by ``tune.py``, is trained on the
  dev set only, and is scored on the test set once. Its abstention gate is trained the same
  way. This is the model shipped to the browser.

``run_benchmark`` returns a JSON-serializable report; ``reporting`` turns it into files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .abstain import QUERY_FEATURES, Abstainer, query_features
from .chunking import load_corpus
from .config import DEFAULT, Config
from .crossfit import FinalSystem, expanded_index, fit_final
from .evaluate import (
    Question,
    RunResult,
    load_questions,
    run_reranker_cv,
    run_retriever,
    score_rankings,
)
from .pipeline import Backend, RAGIndex
from .retrievers import PRFRetriever
from .stats import auroc, bootstrap_ci, paired_bootstrap

__all__ = ["FINAL", "Benchmark", "run_benchmark"]

Report = dict[str, Any]
FINAL = "Final system (trained on dev)"
PROTOCOL = (
    "Ablations use defaults, with the reranker cross-validated on the test set. "
    "The final system is tuned and trained on the dev set only and scored on the test set once"
)
CV_LTR = "Hybrid + LTR reranker (CV on test)"


@dataclass
class Benchmark:
    """Everything a report needs, kept in memory for the explorer export."""

    backend: Backend
    index: RAGIndex  # the final system, fitted on dev
    questions: list[Question]  # test set
    runs: list[RunResult]
    report: Report

    @property
    def final(self) -> RunResult:
        return self.runs[-1]


def _cv(name: str, index: RAGIndex, questions: list[Question]) -> tuple[RunResult, float, list[dict[str, float]]]:
    c = index.config
    cv = run_reranker_cv(
        name, index.hybrid.search, index.new_reranker, questions,
        depth=c.rerank_depth, folds=c.cv_folds, seed=c.cv_seed,
    )  # fmt: skip
    return cv.run, cv.candidate_recall, cv.weights


def evaluate_fitted(name: str, index: RAGIndex, test: list[Question]) -> RunResult:
    """Score an index whose reranker was trained elsewhere (on dev)."""
    rankings: dict[str, list[int]] = {}
    top: dict[str, float] = {}
    for q in test:
        hits = index.retrieve(q.question, k=index.config.rerank_depth)
        rankings[q.id] = [h.chunk_idx for h in hits]
        top[q.id] = hits[0].score
    return score_rankings(name, test, rankings, top)


def _ablations(backend: Backend, config: Config) -> tuple[list[RunResult], list[Question]]:
    plain = RAGIndex.build(backend, config, contextual=False)
    index = RAGIndex.build(backend, config)
    test = load_questions(config.paths.questions, index.chunks)
    prf = PRFRetriever(index.bm25, config.prf_docs, config.prf_terms, config.prf_weight)
    # document expansion alone: chunks expanded with every dev question, nothing else learned
    dev = load_questions(config.paths.dev_questions, index.chunks)
    expanded = expanded_index(index.chunks, dev, replace(config, doc_expansion=True), backend)
    runs = [
        run_retriever("BM25", plain.bm25.search, test),
        run_retriever("BM25 + contextual headers", index.bm25.search, test),
        run_retriever("BM25 + PRF expansion", prf.search, test),
        run_retriever(f"Dense ({index.dense.embedder.name})", index.dense.search, test),
        run_retriever("Dense + doc expansion", expanded.dense.search, test),
        run_retriever("Hybrid (RRF)", index.hybrid.search, test),
        _cv(CV_LTR, index, test)[0],
    ]
    if backend == "hf":  # pragma: no cover - needs model downloads
        from .rerank import CrossEncoderReranker

        ce = CrossEncoderReranker(index.chunks)
        runs.append(
            run_reranker_cv(
                "Hybrid + cross-encoder", index.hybrid.search, lambda: ce, test,
                depth=config.rerank_depth, folds=config.cv_folds, seed=config.cv_seed,
            ).run
        )  # fmt: skip
    return runs, test


def _changed(tuned: Config, base: Config) -> dict[str, Any]:
    return {f.name: getattr(tuned, f.name) for f in fields(tuned) if getattr(tuned, f.name) != getattr(base, f.name)}


def _dense_run(runs: list[RunResult]) -> RunResult:
    return next(r for r in runs if r.name.startswith("Dense"))


def significance(runs: list[RunResult], config: Config) -> Report:
    by_name = {r.name: r for r in runs}
    final, dense = runs[-1], _dense_run(runs)
    pairs = [(final, by_name["BM25"]), (final, dense), (final, by_name[CV_LTR]), (by_name["Hybrid (RRF)"], dense)]
    out: Report = {}
    for metric in ("hit@1", "recall@5", "mrr@10"):
        out[metric] = {
            "ci": {r.name: bootstrap_ci(r.per_query[metric], config.bootstrap_samples) for r in runs},
        } | {
            f"{a.name} vs {b.name}": paired_bootstrap(
                a.per_query[metric], b.per_query[metric], config.bootstrap_samples
            ).as_dict()
            for a, b in pairs
        }
    return out


def abstention(system: FinalSystem, test: list[Question], final: RunResult) -> Report:
    """Gate trained on cross-fitted dev signals, scored on the test set once."""
    index, cf = system.index, system.training
    X_test = np.array([query_features(index, q.question, final.rankings[q.id][0], final.top_score[q.id]) for q in test])
    y_test = np.array([q.answerable for q in test])

    def operating_point(keep: float) -> tuple[Abstainer, NDArray[np.bool_]]:
        gate = Abstainer(keep).fit(cf.gate_features, cf.gate_labels)
        return gate, gate.score(X_test) >= gate.threshold

    gate, answer = operating_point(index.config.abstain_keep)
    scores = gate.score(X_test)
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y_test), np.flatnonzero(~y_test)
    boots = [auroc(scores[rng.choice(pos, len(pos))], scores[rng.choice(neg, len(neg))]) for _ in range(2000)]

    def signal_auroc(col: int, name: str) -> float:
        s = X_test[:, col] * (-1 if name == "oov_rate" else 1)  # more unknown words means less answerable
        return round(auroc(s[y_test], s[~y_test]), 3)

    tradeoff = []
    for keep in (0.6, 0.7, 0.8, 0.9, 0.95):
        _, ans = operating_point(keep)
        tradeoff.append(
            {
                "target_keep": keep,
                "answerable_kept": round(float(ans[y_test].mean()), 3),
                "unanswerable_abstained": round(float((~ans[~y_test]).mean()), 3),
            }
        )

    n_dev_neg = int((~cf.gate_labels).sum())
    correct = np.array([q.answerable and final.rankings[q.id][0] in q.relevant for q in test])
    return {
        "trained_on": f"dev set ({len(cf.gate_labels) - n_dev_neg} answerable, {n_dev_neg} unanswerable)",
        "auroc_single_signals": {n: signal_auroc(i, n) for i, n in enumerate(QUERY_FEATURES)},
        "auroc_classifier": round(auroc(scores[y_test], scores[~y_test]), 3),
        "auroc_classifier_ci": [round(float(np.quantile(boots, q)), 3) for q in (0.025, 0.975)],
        "threshold": round(gate.threshold, 4),
        "tradeoff": tradeoff,
        "unanswerable_abstained": round(float((~answer[~y_test]).mean()), 3),
        "answerable_kept": round(float(answer[y_test].mean()), 3),
        "correct_top1_kept": round(float(answer[correct].mean()), 3),
        "n_unanswerable": int((~y_test).sum()),
        "decisions": {q.id: bool(a) for q, a in zip(test, answer, strict=True)},
    }


def latency(index: RAGIndex, questions: list[Question], repeats: int = 3) -> Report:
    assert index.reranker is not None, "latency needs a fitted index"
    depth = index.config.rerank_depth
    samples: dict[str, list[float]] = {"bm25": [], "dense": [], "hybrid (both + fusion)": [], "rerank": []}
    for _ in range(repeats):
        for q in questions:
            t0 = time.perf_counter()
            index.bm25.search(q.question, depth)
            t1 = time.perf_counter()
            index.dense.search(q.question, depth)
            t2 = time.perf_counter()
            cands = index.hybrid.search(q.question, depth)
            t3 = time.perf_counter()
            index.reranker.rerank(q.question, cands)
            t4 = time.perf_counter()
            for stage, dt in zip(samples, (t1 - t0, t2 - t1, t3 - t2, t4 - t3), strict=True):
                samples[stage].append(dt * 1000)
    return {
        k: {"p50_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.quantile(v, 0.95)), 2)}
        for k, v in samples.items()
    }


def chunk_sweep(backend: Backend, config: Config, sizes: tuple[int, ...] = (30, 45, 60, 90, 150)) -> list[Report]:
    """Same questions, same labels, different chunking. Possible only because labels are evidence spans."""
    rows = []
    for size in sizes:
        chunks = load_corpus(config.paths.corpus, max_words=size, overlap=size // 4)
        questions = load_questions(config.paths.questions, chunks, strict=False)
        index = RAGIndex.from_chunks(chunks, backend, config)
        answerable = [q for q in questions if q.answerable]
        rows.append(
            {
                "max_words": size,
                "n_chunks": len(chunks),
                "evidence_intact": round(float(np.mean([bool(q.relevant) for q in answerable])), 3),
                "dense recall@5": round(run_retriever("d", index.dense.search, questions).mean("recall@5"), 3),
                "hybrid recall@5": round(run_retriever("h", index.hybrid.search, questions).mean("recall@5"), 3),
                "hybrid+ltr recall@5": round(_cv("ltr", index, questions)[0].mean("recall@5"), 3),
            }
        )
    return rows


def run_benchmark(
    backend: Backend = "offline", config: Config = DEFAULT, *, sweep: bool = True, tuned: Config | None = None
) -> Benchmark:
    runs, test = _ablations(backend, config)

    tuned = tuned or config.tuned()
    system = fit_final(tuned, backend=backend)
    final_index, dev = system.index, system.dev
    final = evaluate_fitted(FINAL, final_index, test)
    runs.append(final)

    answerable = [q for q in test if q.answerable]
    depth = tuned.rerank_depth
    ceiling = float(np.mean([any(h.chunk_idx in q.relevant for h in final_index.hybrid.search(q.question, depth))
                             for q in answerable]))  # fmt: skip
    assert final_index.reranker is not None
    report: Report = {
        "backend": backend,
        "protocol": PROTOCOL,
        "tuned_overrides": _changed(tuned, config),
        "n_chunks": len(final_index.chunks),
        "n_questions": len(answerable),
        "n_unanswerable": len(test) - len(answerable),
        "n_dev_questions": len(dev),
        "candidate_recall": round(ceiling, 3),
        "candidate_depth": depth,
        "runs": [
            r.row()
            | {
                "per_query_hit@1": r.per_query["hit@1"].astype(int).tolist(),
                "per_query_hit@5": r.per_query["recall@5"].astype(int).tolist(),
            }
            for r in runs
        ],
        "significance": significance(runs, config),
        "abstention": abstention(system, test, final),
        "latency": latency(final_index, test),
        "reranker_weights": {k: round(v, 3) for k, v in final_index.reranker.weights().items()},
        "chunk_sweep": chunk_sweep(backend, config) if sweep else [],
    }  # fmt: skip
    return Benchmark(backend, final_index, test, runs, report)

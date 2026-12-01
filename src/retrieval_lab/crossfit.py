"""Cross-fitting: training signals that never see their own question.

Two things in the final system learn from labeled questions: the reranker, and
the abstention gate. With document expansion a third one does too, the index,
because each chunk is expanded with the questions it answers. If a dev question's
own text were inside the index while computing its training features, the
reranker would learn that "the question appears almost verbatim in the right
chunk", which never happens for a new question.

So for every fold of the dev set this module builds an index expanded only with
the *other* folds' questions, computes the fold's reranker features and gate
features there, and keeps everything out of fold. The same routine scores
configs during tuning and trains the final system.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone

from .abstain import query_features
from .chunking import Chunk, expand_chunks
from .config import Config
from .evaluate import Question, RunResult, score_rankings
from .pipeline import Backend, RAGIndex
from .retrievers import Hit

__all__ = ["CrossFit", "FinalSystem", "assign_folds", "cross_fit", "expanded_index", "fit_final", "train_final"]


def expanded_index(
    chunks: Sequence[Chunk], questions: Sequence[Question], config: Config, backend: Backend = "offline"
) -> RAGIndex:
    """An index whose chunks are expanded with ``questions`` when the config asks for it."""
    if config.doc_expansion:
        chunks = expand_chunks(chunks, ((q.question, q.relevant) for q in questions if q.answerable))
    return RAGIndex.from_chunks(list(chunks), backend, config)


@dataclass
class CrossFit:
    run: RunResult  # out-of-fold rankings of the questions it was given
    features: NDArray[np.float32]  # reranker features, every candidate of every question
    labels: NDArray[np.int_]
    gate_features: NDArray[np.float64]  # one row of gate features per question, out of fold
    gate_labels: NDArray[np.bool_]


def assign_folds(questions: Sequence[Question], k: int, seed: int) -> list[list[int]]:
    """Folds where questions answered by the same chunk never share a fold.

    This makes validation look like deployment: when a question is scored, the other logged
    question about its section is already in the expanded index, as it would be in production.
    Unanswerable questions are spread round robin.
    """
    rng = np.random.default_rng(seed)
    groups: dict[frozenset[int], list[int]] = {}
    unanswerable: list[int] = []
    for i, q in enumerate(questions):
        if q.answerable:
            groups.setdefault(frozenset(q.relevant), []).append(i)
        else:
            unanswerable.append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    cursor = 0
    for key in rng.permutation(len(groups)):
        members = list(groups.values())[key]
        if len(members) > k:
            raise ValueError(f"a section has {len(members)} questions but there are only {k} folds")
        for m in members:
            folds[cursor % k].append(m)
            cursor += 1
    for n, i in enumerate(rng.permutation(unanswerable)):
        folds[n % k].append(int(i))
    return folds


def cross_fit(
    chunks: Sequence[Chunk], questions: Sequence[Question], config: Config, backend: Backend = "offline"
) -> CrossFit:
    folds = assign_folds(questions, config.cv_folds, config.cv_seed)
    shared = None if config.doc_expansion else RAGIndex.from_chunks(list(chunks), backend, config)

    fold_data = []
    for test_idx in folds:
        held_out = set(test_idx)
        train = [q for i, q in enumerate(questions) if i not in held_out]
        index = shared or expanded_index(chunks, train, config, backend)
        reranker = index.new_reranker()
        rows = []
        for i in test_idx:
            q = questions[i]
            cands = index.hybrid.search(q.question, config.rerank_depth)
            X = reranker.featurize(q.question, cands)
            y = np.array([int(h.chunk_idx in q.relevant) for h in cands])
            rows.append((q, cands, X, y))
        fold_data.append((index, reranker, rows))

    rankings: dict[str, list[int]] = {}
    top: dict[str, float] = {}
    gate_rows: list[list[float]] = []
    gate_y: list[bool] = []
    for k, (index, reranker, rows) in enumerate(fold_data):
        others = [r for j, (_, _, rs) in enumerate(fold_data) if j != k for r in rs]
        model = clone(reranker.model).fit(np.vstack([r[2] for r in others]), np.concatenate([r[3] for r in others]))
        for q, cands, X, _ in rows:
            p = model.predict_proba(X)[:, 1]
            order_k = np.argsort(-p, kind="stable")
            rankings[q.id] = [cands[i].chunk_idx for i in order_k]
            top[q.id] = float(p[order_k[0]])
            best = Hit(rankings[q.id][0], top[q.id])
            gate_rows.append(query_features(index, q.question, best.chunk_idx, best.score))
            gate_y.append(q.answerable)

    all_rows = [r for _, _, rs in fold_data for r in rs]
    return CrossFit(
        run=score_rankings("cross-fit", questions, rankings, top),
        features=np.vstack([r[2] for r in all_rows]),
        labels=np.concatenate([r[3] for r in all_rows]),
        gate_features=np.array(gate_rows),
        gate_labels=np.array(gate_y),
    )


@dataclass
class FinalSystem:
    index: RAGIndex
    training: CrossFit  # the out-of-fold dev signals everything was trained on
    dev: list[Question]


def fit_final(config: Config, dev: Sequence[Question] | None = None, backend: Backend = "offline") -> FinalSystem:
    """The shipped system: settings from ``config``, every learned part trained on the dev set only.

    The index is expanded with every dev question (when configured); reranker and gate learn
    from cross-fitted, out-of-fold features, so none of them saw its own question.
    """
    from .abstain import Abstainer
    from .chunking import load_corpus
    from .evaluate import load_questions

    chunks = load_corpus(config.paths.corpus, config.chunk_words, config.chunk_overlap)
    dev = list(dev) if dev is not None else load_questions(config.paths.dev_questions, chunks)
    cf = cross_fit(chunks, dev, config, backend)
    index = expanded_index(chunks, dev, config, backend)
    index.reranker = index.new_reranker().fit_matrix(cf.features, cf.labels)
    index.gate = Abstainer(config.abstain_keep).fit(cf.gate_features, cf.gate_labels)
    return FinalSystem(index, cf, dev)


def train_final(config: Config, backend: Backend = "offline") -> RAGIndex:
    return fit_final(config, backend=backend).index

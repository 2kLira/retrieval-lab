import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from retrieval_lab import RAGIndex
from retrieval_lab.export_web import quantize
from retrieval_lab.retrievers import Hit, PRFRetriever, reciprocal_rank_fusion, top_k


def test_top_k_breaks_ties_by_index() -> None:
    hits = top_k(np.array([0.5, 1.0, 0.5, 1.0], dtype=np.float32), 4)
    assert [h.chunk_idx for h in hits] == [1, 3, 0, 2]


def test_bm25_returns_only_matching_chunks(index: RAGIndex) -> None:
    assert index.bm25.search("zzzz qqqq", 10) == []
    assert all(h.score > 0 for h in index.bm25.search("manchas de vino", 50))


def test_bm25_finds_an_exact_section(index: RAGIndex) -> None:
    top = index.bm25.search("cheques personales", 1)[0]
    assert index.chunks[top.chunk_idx].heading == "Métodos de pago aceptados"


def test_dense_embeddings_are_unit_length(index: RAGIndex) -> None:
    assert np.allclose(np.linalg.norm(index.dense.matrix, axis=1), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(index.dense.embedder.embed_query("seda")), 1.0, atol=1e-5)


def test_prf_keeps_original_terms_at_full_weight(index: RAGIndex) -> None:
    terms = PRFRetriever(index.bm25).expanded("manchas de vino tinto")
    assert terms["vino"] == 1
    assert any(w < 1 for w in terms.values())


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[Hit(1, 9.0), Hit(2, 8.0)], [Hit(2, 0.9), Hit(3, 0.8)]])
    assert fused[0].chunk_idx == 2


ranked_lists = st.lists(st.lists(st.integers(0, 30), min_size=1, max_size=10, unique=True), min_size=1, max_size=4)


@given(ranked_lists)
def test_rrf_returns_the_union_sorted_by_score(lists: list[list[int]]) -> None:
    fused = reciprocal_rank_fusion([[Hit(i, 0.0) for i in lst] for lst in lists])
    assert {h.chunk_idx for h in fused} == {i for lst in lists for i in lst}
    scores = [h.score for h in fused]
    assert scores == sorted(scores, reverse=True)


@given(ranked_lists)
def test_rrf_puts_a_unanimous_first_place_first(lists: list[list[int]]) -> None:
    winner = 99
    fused = reciprocal_rank_fusion([[Hit(winner, 0.0)] + [Hit(i, 0.0) for i in lst] for lst in lists])
    assert fused[0].chunk_idx == winner


@given(st.integers(1, 8), st.integers(1, 64), st.integers(0, 2**32 - 1), st.sampled_from([8, 16]))
def test_quantization_error_is_bounded(rows: int, cols: int, seed: int, bits: int) -> None:
    m = np.random.default_rng(seed).normal(size=(rows, cols)).astype(np.float32)
    codes, scale = quantize(m, bits)
    error = np.abs(codes * scale[:, None] - m)
    assert np.all(error <= scale[:, None] / 2 + 1e-6)


@given(ranked_lists)
def test_rrf_with_zero_weight_ignores_that_ranking(lists: list[list[int]]) -> None:
    hits = [[Hit(i, 0.0) for i in lst] for lst in lists]
    only_first = reciprocal_rank_fusion(hits[:1])
    weighted = reciprocal_rank_fusion(hits, weights=[1.0] + [0.0] * (len(hits) - 1))
    assert [h.chunk_idx for h in weighted][: len(only_first)] == [h.chunk_idx for h in only_first]


def test_rrf_rejects_mismatched_weights() -> None:
    import pytest

    with pytest.raises(ValueError, match="one weight"):
        reciprocal_rank_fusion([[Hit(1, 0.0)]], weights=[1.0, 2.0])

"""Unit tests for core/fusion.py: RRF, abstention gate, citation validation."""

import pytest

from depguard.core.fusion import (
    ABSTENTION_THRESHOLD,
    RRF_K,
    apply_abstention,
    rrf_fuse,
    validate_citations,
)
from depguard.core.models import BreakingChangeCitation, RerankedChunk, RetrievalChunk


def make_chunk(chunk_id: str) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        package="fastapi",
        release_version="0.100.0",
        version_int=100_000,
        heading="Breaking Changes",
        text=f"changelog text for {chunk_id}",
        source_url="https://github.com/fastapi/fastapi/releases",
    )


def make_reranked(chunk_id: str, score: float) -> RerankedChunk:
    return RerankedChunk(chunk=make_chunk(chunk_id), score=score)


def make_citation(chunk_id: str) -> BreakingChangeCitation:
    return BreakingChangeCitation(
        summary="Behavior changed",
        chunk_id=chunk_id,
        release_version="0.100.0",
        source_url="https://github.com/fastapi/fastapi/releases",
        severity="breaking",
    )


class TestRRFFusion:
    def test_chunk_in_both_rankings_ranks_first(self):
        bm25 = [make_chunk("c1"), make_chunk("c2"), make_chunk("c3")]
        dense = [make_chunk("c2"), make_chunk("c4")]
        fused = rrf_fuse([bm25, dense])
        assert fused[0].chunk.chunk_id == "c2"
        assert fused[0].rrf_score == pytest.approx(1.0 / (RRF_K + 2) + 1.0 / (RRF_K + 1))
        assert len(fused) == 4

    def test_union_of_all_chunks_present(self):
        bm25 = [make_chunk("a"), make_chunk("b")]
        dense = [make_chunk("c")]
        fused = rrf_fuse([bm25, dense])
        assert {f.chunk.chunk_id for f in fused} == {"a", "b", "c"}

    def test_single_ranking_preserves_order(self):
        ranking = [make_chunk("x"), make_chunk("y"), make_chunk("z")]
        fused = rrf_fuse([ranking])
        assert [f.chunk.chunk_id for f in fused] == ["x", "y", "z"]

    def test_empty_inputs(self):
        assert rrf_fuse([]) == []
        assert rrf_fuse([[], []]) == []

    def test_ties_break_deterministically_by_chunk_id(self):
        fused = rrf_fuse([[make_chunk("b")], [make_chunk("a")]])
        assert [f.chunk.chunk_id for f in fused] == ["a", "b"]


class TestAbstentionGate:
    def test_keeps_only_chunks_above_threshold(self):
        reranked = [make_reranked("high", 0.9), make_reranked("mid", 0.5), make_reranked("low", 0.34)]
        kept = apply_abstention(reranked)
        assert [r.chunk.chunk_id for r in kept] == ["high", "mid"]

    def test_sorted_best_first(self):
        reranked = [make_reranked("worse", 0.4), make_reranked("best", 0.95)]
        kept = apply_abstention(reranked)
        assert kept[0].chunk.chunk_id == "best"

    def test_all_below_threshold_abstains(self):
        reranked = [make_reranked("a", 0.1), make_reranked("b", 0.2)]
        assert apply_abstention(reranked) == []

    def test_empty_input_abstains(self):
        assert apply_abstention([]) == []

    def test_top_k_limit(self):
        reranked = [make_reranked(f"c{i}", 0.5 + i * 0.01) for i in range(7)]
        kept = apply_abstention(reranked)
        assert len(kept) == 5

    def test_default_threshold_matches_design(self):
        assert ABSTENTION_THRESHOLD == 0.35

    def test_custom_threshold(self):
        reranked = [make_reranked("a", 0.5)]
        assert apply_abstention(reranked, threshold=0.6) == []
        assert len(apply_abstention(reranked, threshold=0.4)) == 1


class TestCitationValidation:
    def test_valid_and_hallucinated_split(self):
        citations = [make_citation("c1"), make_citation("ghost"), make_citation("c2")]
        result = validate_citations(citations, ["c1", "c2"])
        assert [c.chunk_id for c in result.valid] == ["c1", "c2"]
        assert [c.chunk_id for c in result.rejected] == ["ghost"]

    def test_all_valid(self):
        citations = [make_citation("c1"), make_citation("c2")]
        result = validate_citations(citations, ["c1", "c2"])
        assert result.rejected == []
        assert len(result.valid) == 2

    def test_empty_citations(self):
        result = validate_citations([], ["c1"])
        assert result.valid == []
        assert result.rejected == []

    def test_empty_valid_ids_rejects_everything(self):
        citations = [make_citation("c1")]
        result = validate_citations(citations, [])
        assert result.valid == []
        assert len(result.rejected) == 1

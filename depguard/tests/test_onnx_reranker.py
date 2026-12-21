"""Tests for adapters/onnx_reranker.py.

Scoring tests require the downloaded MiniLM cross-encoder and are skipped
when the model files are absent (same policy as the embedder tests).
"""

import pytest

from depguard.adapters.onnx_reranker import (
    DEFAULT_MODEL_DIR,
    OnnxReranker,
    RerankerModelMissing,
)
from depguard.core.models import RetrievalChunk

model_exported = (DEFAULT_MODEL_DIR / "tokenizer.json").exists() and any(
    (DEFAULT_MODEL_DIR / name).exists()
    for name in ("model.onnx", "model_optimized.onnx", "model_quantized.onnx")
)


def make_chunk(chunk_id: str, text: str, heading: str = "") -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        package="httpx",
        release_version="0.25.0",
        version_int=25_000,
        heading=heading,
        text=text,
        source_url="https://github.com/encode/httpx/releases/tag/0.25.0",
    )


def test_missing_model_raises_with_download_hint(tmp_path):
    with pytest.raises(RerankerModelMissing, match="one-time download"):
        OnnxReranker(model_dir=tmp_path / "nonexistent")


@pytest.fixture(scope="module")
def reranker():
    return OnnxReranker()


@pytest.mark.skipif(not model_exported, reason="reranker model not downloaded")
class TestReranking:
    async def test_relevant_chunk_outranks_irrelevant(self, reranker):
        query = "httpx 0.25.0 breaking changes deprecations incompatible removed arguments"
        relevant = make_chunk(
            "relevant",
            "Deprecations\n\nThe `app` argument is deprecated and will be removed; "
            "use `transport=ASGITransport(...)` instead.",
            heading="Deprecations",
        )
        irrelevant = make_chunk(
            "irrelevant",
            "Added\n\nSupport for HTTP/2 push and new logging hooks.",
            heading="Added",
        )

        ranked = await reranker.rerank(query, [irrelevant, relevant], top_k=2)

        assert [item.chunk.chunk_id for item in ranked] == ["relevant", "irrelevant"]
        assert ranked[0].score > ranked[1].score
        assert all(0.0 <= item.score <= 1.0 for item in ranked)

    async def test_deterministic_scores(self, reranker):
        query = "removed the legacy proxy argument"
        chunks = [make_chunk("a", "Removed the legacy proxy argument.")]
        first = await reranker.rerank(query, chunks, top_k=1)
        second = await reranker.rerank(query, chunks, top_k=1)
        assert first[0].score == pytest.approx(second[0].score, abs=1e-6)

    async def test_top_k_truncates_and_orders(self, reranker):
        query = "breaking changes"
        chunks = [make_chunk(str(i), f"Changelog entry number {i}.") for i in range(8)]
        ranked = await reranker.rerank(query, chunks, top_k=3)
        assert len(ranked) == 3
        assert [item.score for item in ranked] == sorted(
            (item.score for item in ranked), reverse=True
        )

    async def test_empty_chunks_returns_empty(self, reranker):
        assert await reranker.rerank("anything", [], top_k=5) == []

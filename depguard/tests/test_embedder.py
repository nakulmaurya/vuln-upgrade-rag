"""Tests for ingestion/embedder.py.

The encoding tests require the one-time ONNX model export and are skipped
when model files are not present (documented in embedder.py). The error
path is always tested.
"""

import math
from pathlib import Path

import pytest

from depguard.ingestion.embedder import (
    DEFAULT_MODEL_DIR,
    VECTOR_DIM,
    ModelNotExported,
    OnnxEmbedder,
)

model_exported = (
    DEFAULT_MODEL_DIR / "tokenizer.json"
).exists() and any(
    (DEFAULT_MODEL_DIR / name).exists()
    for name in ("model.onnx", "model_optimized.onnx", "model_fp16.onnx")
)


def test_missing_model_raises_with_export_instructions(tmp_path):
    with pytest.raises(ModelNotExported, match="optimum-cli export onnx"):
        OnnxEmbedder(model_dir=tmp_path / "nonexistent")


@pytest.fixture(scope="module")
def embedder():
    return OnnxEmbedder()


@pytest.mark.skipif(not model_exported, reason="ONNX model not exported yet")
class TestEncoding:

    def test_vector_shape_and_unit_norm(self, embedder):
        vectors = embedder.encode(["breaking change in the config system"])
        assert len(vectors) == 1
        assert len(vectors[0]) == VECTOR_DIM
        norm = math.sqrt(sum(v * v for v in vectors[0]))
        assert norm == pytest.approx(1.0, abs=1e-3)

    def test_batch_matches_single(self, embedder):
        texts = ["alpha beta gamma", "delta epsilon zeta"]
        batched = embedder.encode(texts)
        singles = [embedder.encode([text])[0] for text in texts]
        for batch_vec, single_vec in zip(batched, singles):
            assert batch_vec == pytest.approx(single_vec, abs=1e-5)

    def test_deterministic(self, embedder):
        first = embedder.encode(["some changelog text"])[0]
        second = embedder.encode(["some changelog text"])[0]
        assert first == pytest.approx(second, abs=1e-6)

    def test_query_prefix_changes_vector(self, embedder):
        plain = embedder.encode(["what breaks between versions"])[0]
        query = embedder.encode(["what breaks between versions"], is_query=True)[0]
        assert plain != pytest.approx(query, abs=1e-4)

    def test_similar_texts_closer_than_different(self, embedder):
        def cosine(a, b):
            return sum(x * y for x, y in zip(a, b))

        anchor = embedder.encode(["removed deprecated API endpoint"])[0]
        similar = embedder.encode(["deprecated API was removed"])[0]
        different = embedder.encode(["added a new helper function"])[0]
        assert cosine(anchor, similar) > cosine(anchor, different)

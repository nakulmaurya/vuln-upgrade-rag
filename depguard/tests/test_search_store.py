"""Tests for adapters/search_store.py against a real Qdrant container."""

import math

import pytest
from qdrant_client import AsyncQdrantClient

from depguard.adapters.search_store import QdrantSearchStore, SearchStoreError
from depguard.ingestion.indexer import index_corpus

COLLECTION = "test-search-store"

RECORDS = [
    {
        "package": "httpx",
        "version": "0.24.0",
        "body": (
            "## Breaking Changes\n\n"
            "The app shortcut on the client is removed; use transport= instead."
        ),
    },
    {
        "package": "httpx",
        "version": "0.25.0",
        "body": (
            "## Deprecations\n\n"
            "The app argument is deprecated, use transport=ASGITransport.\n\n"
            "## Added\n\nHTTP/2 push support."
        ),
    },
    {
        "package": "httpx",
        "version": "0.26.0",
        "body": (
            "## Breaking Changes\n\n"
            "Removed the legacy proxy argument from the client constructor."
        ),
    },
]


def fake_encode(texts):
    """Deterministic 384-dim unit vectors (same scheme as test_indexer)."""
    vectors = []
    for text in texts:
        seed = int.from_bytes(text.encode("utf-8")[:16], "big") or 1
        vector = [((seed >> (i % 61)) % 97) / 97.0 for i in range(384)]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vectors.append([v / norm for v in vector])
    return vectors


class FakeEmbedder:
    def __init__(self):
        self.calls: list[dict] = []

    def encode(self, texts, *, is_query=False):
        self.calls.append({"texts": list(texts), "is_query": is_query})
        return fake_encode(texts)


@pytest.fixture
async def async_qdrant(qdrant_url):
    client = AsyncQdrantClient(
        url=qdrant_url, timeout=30.0, check_compatibility=False
    )
    yield client
    await client.close()


@pytest.fixture
def seeded_collection(qdrant_client):
    if qdrant_client.collection_exists(COLLECTION):
        qdrant_client.delete_collection(COLLECTION)
    index_corpus(qdrant_client, RECORDS, fake_encode, collection=COLLECTION)
    yield
    if qdrant_client.collection_exists(COLLECTION):
        qdrant_client.delete_collection(COLLECTION)


async def test_hybrid_search_returns_both_legs_within_strict_window(
    seeded_collection, async_qdrant
):
    embedder = FakeEmbedder()
    store = QdrantSearchStore(async_qdrant, embedder, collection=COLLECTION)

    result = await store.hybrid_search(
        "httpx",
        "0.24.0",
        "0.25.0",
        "removed app shortcut transport",
        top_k=10,
    )

    assert result.dense, "dense leg should return chunks in the window"
    assert result.sparse, "BM25 leg should match 'app'/'transport' in 0.25.0"
    # Strict window: 0.24.0 (excluded lower bound) and 0.26.0 (above target) never appear.
    assert {c.release_version for c in result.dense} == {"0.25.0"}
    assert {c.release_version for c in result.sparse} == {"0.25.0"}
    assert "Deprecations" in {c.heading for c in result.sparse}
    # Query text is embedded with the bge query prefix flag.
    assert embedder.calls == [
        {"texts": ["removed app shortcut transport"], "is_query": True}
    ]
    assert all(c.package == "httpx" for c in result.dense + result.sparse)


async def test_hybrid_search_covers_multi_release_window(
    seeded_collection, async_qdrant
):
    store = QdrantSearchStore(async_qdrant, FakeEmbedder(), collection=COLLECTION)
    result = await store.hybrid_search(
        "httpx", "0.24.0", "0.26.0", "removed app shortcut proxy", top_k=10
    )
    versions = {c.release_version for c in result.dense} | {
        c.release_version for c in result.sparse
    }
    assert versions <= {"0.25.0", "0.26.0"}
    assert "0.26.0" in {c.release_version for c in result.sparse}


async def test_package_filter_is_normalized(seeded_collection, async_qdrant):
    store = QdrantSearchStore(async_qdrant, FakeEmbedder(), collection=COLLECTION)
    result = await store.hybrid_search(
        "HTTPX", "0.24.0", "0.25.0", "app argument deprecated", top_k=5
    )
    assert result.dense and result.sparse


async def test_empty_window_returns_empty_without_embedding(
    seeded_collection, async_qdrant
):
    embedder = FakeEmbedder()
    store = QdrantSearchStore(async_qdrant, embedder, collection=COLLECTION)
    result = await store.hybrid_search("httpx", "0.25.0", "0.25.0", "anything")
    assert result.dense == [] and result.sparse == []
    assert embedder.calls == []


async def test_missing_collection_raises_clear_error(async_qdrant):
    store = QdrantSearchStore(
        async_qdrant, FakeEmbedder(), collection="no-such-collection"
    )
    with pytest.raises(SearchStoreError, match="run the indexer first"):
        await store.hybrid_search("httpx", "0.1.0", "0.2.0", "anything")


async def test_invalid_versions_raise_search_store_error(
    seeded_collection, async_qdrant
):
    store = QdrantSearchStore(async_qdrant, FakeEmbedder(), collection=COLLECTION)
    with pytest.raises(SearchStoreError, match="unparseable version window"):
        await store.hybrid_search("httpx", "not-a-version", "0.25.0", "anything")

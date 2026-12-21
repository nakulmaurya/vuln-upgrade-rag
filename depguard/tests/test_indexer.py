"""Tests for ingestion/indexer.py against a real Qdrant container (Docker)."""

import json
import math

import pytest
from qdrant_client import models

from depguard.ingestion.indexer import (
    ensure_collection,
    existing_packages,
    group_by_package,
    index_corpus,
    load_corpus_records,
)
from depguard.ingestion.packages import load_packages

# Use the real registry so the smoke path mirrors production; keep it tiny.
ENTRY = next(entry for entry in load_packages() if entry.name == "httpx")
RECORDS = [
    {
        "package": "httpx",
        "repo": ENTRY.repo,
        "tag": "0.24.0",
        "version": "0.24.0",
        "name": "0.24.0",
        "published_at": "2023-04-05T00:00:00Z",
        "url": "https://github.com/encode/httpx/releases/0.24.0",
        "body": (
            "## Breaking Changes\n\nThe `app` shortcut on the client is removed; "
            "use `transport=` instead.\n\n"
            "## What's Changed\n\nTimeout defaults now apply to connect as well.\n\n"
            "## Added\n\nNew `httpx.Client(verify=...)` options."
        ),
    },
    {
        "package": "httpx",
        "repo": ENTRY.repo,
        "tag": "0.25.0",
        "version": "0.25.0",
        "name": "0.25.0",
        "published_at": "2023-09-08T00:00:00Z",
        "url": "https://github.com/encode/httpx/releases/0.25.0",
        "body": (
            "## Deprecations\n\n`app=...` argument is deprecated, use `transport=ASGITransport(...)`.\n\n"
            "## Added\n\nSupport for HTTP/2 push."
        ),
    },
]


def fake_encode(texts):
    """Deterministic 384-dim vectors: unit direction derived per-text hash."""
    vectors = []
    for text in texts:
        seed = int.from_bytes(text.encode("utf-8")[:16], "big") or 1
        vector = [((seed >> (i % 61)) % 97) / 97.0 for i in range(384)]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vectors.append([v / norm for v in vector])
    return vectors


def test_load_corpus_records_filters_by_only(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with (corpus / "httpx.jsonl").open("w", encoding="utf-8") as handle:
        for record in RECORDS:
            handle.write(json.dumps(record) + "\n")
    (corpus / "fastapi.jsonl").write_text('{"package": "fastapi"}\n', encoding="utf-8")

    assert len(load_corpus_records(corpus)) == 3
    assert len(load_corpus_records(corpus, only={"httpx"})) == 2
    assert len(load_corpus_records(corpus, only={"fastapi"})) == 1


async def test_end_to_end_index_filter_and_bm25_query(qdrant_client):
    collection = "test-changelogs"

    written = index_corpus(
        qdrant_client, RECORDS, fake_encode, collection=collection
    )
    assert written == 5  # 3 sections + 2 sections across the two releases

    # Idempotency: re-running overwrites, never duplicates.
    written_again = index_corpus(
        qdrant_client, RECORDS, fake_encode, collection=collection
    )
    assert written_again == written
    assert qdrant_client.count(collection).count == 5

    # Strict semver pre-filter: package == httpx AND 0.24.0 < version <= 0.25.0
    query_filter = models.Filter(
        must=[
            models.FieldCondition(key="package", match=models.MatchValue(value="httpx")),
            models.FieldCondition(
                key="version_int",
                range=models.Range(gt=24_000, lte=25_000),
            ),
        ]
    )
    dense_vector = fake_encode(["app shortcut removed transport"])[0]
    hits = qdrant_client.query_points(
        collection,
        query=dense_vector,
        query_filter=query_filter,
        limit=10,
        with_payload=True,
    ).points
    assert len(hits) == 2  # both 0.25.0 chunks (0.24.0 is outside the window)
    payloads = {hit.payload["heading"] for hit in hits}
    assert "Deprecations" in payloads

    # BM25 half of hybrid search: TextQuery over the full-text index.
    bm25_hits = qdrant_client.query_points(
        collection,
        query=models.TextQuery(text="removed app shortcut transport"),
        using="text",
        query_filter=query_filter,
        limit=10,
        with_payload=True,
    ).points
    assert bm25_hits, "BM25 text query should return the deprecation chunk"


async def test_ensure_collection_is_idempotent(qdrant_client):
    ensure_collection(qdrant_client, "test-changelogs")
    ensure_collection(qdrant_client, "test-changelogs")  # no error, no recreation
    assert qdrant_client.collection_exists("test-changelogs")


async def test_empty_records_write_nothing(qdrant_client):
    written = index_corpus(qdrant_client, [], fake_encode, collection="test-changelogs")
    assert written == 0
    assert qdrant_client.count("test-changelogs").count == 0


def test_group_by_package_preserves_order():
    records = [
        {"package": "httpx"},
        {"package": "fastapi"},
        {"package": "httpx"},
    ]
    grouped = group_by_package(records)
    assert list(grouped) == ["httpx", "fastapi"]
    assert len(grouped["httpx"]) == 2


async def test_index_corpus_streams_package_by_package(qdrant_client):
    collection = "test-changelogs"
    records = RECORDS + [
        {
            "package": "fastapi",
            "version": "0.100.0",
            "body": "## Breaking Changes\n\nRemoved the legacy `on_event` hooks.",
        }
    ]
    events: list[tuple[str, int, int]] = []
    written = index_corpus(
        qdrant_client,
        records,
        fake_encode,
        collection=collection,
        on_progress=lambda pkg, chunks, total: events.append((pkg, chunks, total)),
    )
    assert written == 6
    assert [event[0] for event in events] == ["httpx", "fastapi"]
    assert events[-1][2] == written  # running total reaches the final count


async def test_resume_skips_already_indexed_packages(qdrant_client):
    collection = "test-changelogs"
    index_corpus(qdrant_client, RECORDS, fake_encode, collection=collection)

    found = existing_packages(qdrant_client, collection, ["httpx", "fastapi"])
    assert found == {"httpx"}

    skipped_events: list[str] = []
    written = index_corpus(
        qdrant_client,
        RECORDS,
        fake_encode,
        collection=collection,
        skip_packages=found,
        on_progress=lambda pkg, _chunks, _total: skipped_events.append(pkg),
    )
    assert written == 0
    assert skipped_events == []

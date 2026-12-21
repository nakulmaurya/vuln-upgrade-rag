"""Qdrant indexer: corpus JSONL -> chunks -> embeddings -> idempotent upserts.

CLI (from repo root, Qdrant reachable at --qdrant-url):
    python -m depguard.ingestion.indexer [--only fastapi,httpx] [--resume]
        [--corpus data/corpus] [--qdrant-url http://localhost:6333]
        [--collection changelogs] [--limit N]

Indexing streams one package at a time (bounded memory, progress lines);
--resume skips packages that already have points, so an interrupted full
run picks up where it stopped.

Collection schema:
- dense vector: bge-small-en-v1.5, 384 dims, cosine
- payload indexes: package (keyword), version_int (integer),
  text (full-text with BM25 scoring enabled for the query-time half
  of hybrid search)
- point ID: int(chunk_id, 16) — 64-bit, deterministic -> idempotent
  re-runs overwrite instead of duplicating.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from depguard.core.parser import normalize_name
from depguard.ingestion.chunker import chunk_release
from depguard.ingestion.embedder import ModelNotExported, OnnxEmbedder, VECTOR_DIM

DEFAULT_COLLECTION = "changelogs"
DEFAULT_QDRANT_URL = "http://localhost:6333"

_PAYLOAD_FIELDS = (
    "chunk_id",
    "package",
    "release_version",
    "version_int",
    "heading",
    "classification",
    "text",
    "source_url",
    "published_at",
)


def ensure_collection(
    client: QdrantClient,
    collection: str,
    vector_size: int = VECTOR_DIM,
) -> None:
    """Create the collection with dense vectors + payload indexes (BM25-ready)."""
    if client.collection_exists(collection):
        return

    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )
    client.create_payload_index(
        collection, "package", models.PayloadSchemaType.KEYWORD
    )
    client.create_payload_index(
        collection, "version_int", models.PayloadSchemaType.INTEGER
    )
    client.create_payload_index(
        collection,
        "text",
        models.TextIndexParams(
            type="text",
            tokenizer=models.TokenizerType.WORD,
            min_token_len=2,
            max_token_len=20,
            lowercase=True,
            scoring=True,  # enable BM25 ranking over this field
        ),
    )


def load_corpus_records(corpus_dir: Path, only: set[str] | None = None) -> list[dict]:
    """Read JSONL corpus files (optionally filtered to specific packages)."""
    records: list[dict] = []
    for path in sorted(Path(corpus_dir).glob("*.jsonl")):
        if only is not None and path.stem not in only:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def build_points(
    records: list[dict],
    encode: Callable[[list[str]], list[list[float]]],
) -> list[models.PointStruct]:
    """Chunk every release record and pair chunks with embedding vectors.

    ``encode`` is injectable: the CLI passes OnnxEmbedder.encode; tests pass
    a deterministic fake so they don't need model files.
    """
    points: list[models.PointStruct] = []
    for record in records:
        chunks = chunk_release(
            record["package"],
            record["version"],
            record.get("body") or "",
            source_url=record.get("url", ""),
            published_at=record.get("published_at", ""),
        )
        if not chunks:
            continue
        vectors = encode([chunk["text"] for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            points.append(
                models.PointStruct(
                    id=int(chunk["chunk_id"], 16),
                    vector=vector,
                    payload={field: chunk[field] for field in _PAYLOAD_FIELDS},
                )
            )
    return points


def group_by_package(records: list[dict]) -> dict[str, list[dict]]:
    """Group corpus records by package, preserving first-seen order."""
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["package"], []).append(record)
    return grouped


def existing_packages(
    client: QdrantClient,
    collection: str,
    packages: list[str],
) -> set[str]:
    """Return the subset of ``packages`` that already has points in the index.

    Used by ``--resume``: a package is either fully indexed or not at all,
    because each package is upserted as one unit (idempotent point IDs).
    """
    found: set[str] = set()
    for package in packages:
        count = client.count(
            collection,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="package", match=models.MatchValue(value=package)
                    )
                ]
            ),
            exact=False,
        ).count
        if count:
            found.add(package)
    return found


ProgressFn = Callable[[str, int, int], None]  # package, chunks, running total


def index_corpus(
    client: QdrantClient,
    records: list[dict],
    encode: Callable[[list[str]], list[list[float]]],
    *,
    collection: str = DEFAULT_COLLECTION,
    batch_size: int = 128,
    skip_packages: set[str] | None = None,
    on_progress: ProgressFn | None = None,
) -> int:
    """Ensure schema, then chunk+embed+upsert one package at a time.

    Streaming per package keeps peak memory bounded (a single package's
    points instead of the whole corpus) and makes a full 33k-chunk index
    resumable: completed packages are already durable in Qdrant, and the
    deterministic point IDs make re-runs overwrite rather than duplicate.
    """
    ensure_collection(client, collection)
    total = 0
    for package, package_records in group_by_package(records).items():
        if skip_packages and package in skip_packages:
            continue
        points = build_points(package_records, encode)
        if points:
            client.upload_points(collection, points, batch_size=batch_size, wait=True)
        total += len(points)
        if on_progress is not None:
            on_progress(package, len(points), total)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index the changelog corpus into Qdrant")
    parser.add_argument("--only", default="", help="comma-separated package names to index")
    parser.add_argument("--corpus", default="data/corpus", help="corpus directory")
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL),
        help="Qdrant URL (or set QDRANT_URL)",
    )
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch", type=int, default=128, help="upsert batch size")
    parser.add_argument("--limit", type=int, default=0, help="index only the first N releases (smoke runs)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip packages that already have points in the collection",
    )
    args = parser.parse_args(argv)

    only = {normalize_name(name) for name in args.only.split(",") if name.strip()} or None
    records = load_corpus_records(Path(args.corpus), only)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("no corpus records found; run fetch_releases first")
        return 1

    try:
        embedder = OnnxEmbedder()
    except ModelNotExported as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    client = QdrantClient(url=args.qdrant_url, timeout=60.0, check_compatibility=False)

    grouped = group_by_package(records)
    skip: set[str] = set()
    if args.resume:
        ensure_collection(client, args.collection)
        skip = existing_packages(client, args.collection, list(grouped))
        if skip:
            print(f"resume: skipping {len(skip)} already-indexed packages", flush=True)

    total_packages = len(grouped) - len(skip)
    done = 0

    def report(package: str, chunks: int, running_total: int) -> None:
        nonlocal done
        done += 1
        print(
            f"  [{done}/{total_packages}] {package}: {chunks} chunks "
            f"(running total {running_total})",
            flush=True,
        )

    count = index_corpus(
        client,
        records,
        embedder.encode,
        collection=args.collection,
        batch_size=args.batch,
        skip_packages=skip,
        on_progress=report,
    )
    print(
        f"indexed {count} chunks from {len(records)} releases into '{args.collection}'",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

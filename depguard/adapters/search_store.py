"""Qdrant hybrid retriever implementing the core RetrieverPort contract.

Two legs, one strict pre-filter (DESIGN.md section 2, step 4):

- dense: the query embedded with bge-small (``is_query=True``) against the
  collection's default 384-dim cosine vector
- sparse: Qdrant's server-side BM25 ``TextQuery`` over the ``text`` payload
  index (``scoring=True``), no client-side term weighting

Both legs share the version window filter
``package == X AND current_int < version_int <= target_int``. The numeric
encoding is what makes the window a single integer range check instead of
string comparison. The two rankings are returned separately: fusion is a
core concern (``core.fusion.rrf_fuse``), so the adapter never merges them.

The client is an ``AsyncQdrantClient``; ONNX embedding is CPU-bound, so it
runs in a worker thread to keep the event loop responsive.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from qdrant_client import AsyncQdrantClient, models

from depguard.core.models import HybridResult, RetrievalChunk
from depguard.core.parser import normalize_name
from depguard.core.semver_ops import VersionParseError, to_version_int

DEFAULT_COLLECTION = "changelogs"
DEFAULT_TOP_K = 20
# The full-text payload index is addressed as the sparse "vector" by name.
TEXT_INDEX_NAME = "text"


class EmbedderLike(Protocol):
    """Structural type for the ONNX embedder (keeps tests model-free)."""

    def encode(
        self, texts: list[str], *, is_query: bool = False
    ) -> list[list[float]]: ...


class SearchStoreError(RuntimeError):
    """The index is missing or the requested version window is invalid."""


class QdrantSearchStore:
    """Hybrid BM25 + dense retrieval, pre-filtered to the upgrade window."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: EmbedderLike,
        *,
        collection: str = DEFAULT_COLLECTION,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._collection = collection
        self._top_k = max(1, top_k)
        self._collection_checked = False

    async def _ensure_collection(self) -> None:
        if self._collection_checked:
            return
        if not await self._client.collection_exists(self._collection):
            raise SearchStoreError(
                f"collection '{self._collection}' does not exist; run the indexer first"
            )
        self._collection_checked = True

    @staticmethod
    def _window_filter(
        package: str, current_int: int, target_int: int
    ) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="package", match=models.MatchValue(value=package)
                ),
                models.FieldCondition(
                    key="version_int",
                    range=models.Range(gt=current_int, lte=target_int),
                ),
            ]
        )

    async def hybrid_search(
        self,
        package: str,
        current_version: str,
        target_version: str,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> HybridResult:
        """Return dense and sparse rankings for one version-bounded query."""
        await self._ensure_collection()

        try:
            current_int = to_version_int(current_version)
            target_int = to_version_int(target_version)
        except VersionParseError as exc:
            raise SearchStoreError(
                f"unparseable version window {current_version!r} -> {target_version!r}"
            ) from exc

        if target_int <= current_int:
            return HybridResult()

        package = normalize_name(package)
        query_filter = self._window_filter(package, current_int, target_int)
        limit = max(1, top_k or self._top_k)

        vector = (
            await asyncio.to_thread(self._embedder.encode, [query], is_query=True)
        )[0]

        dense_response, sparse_response = await asyncio.gather(
            self._client.query_points(
                collection_name=self._collection,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            ),
            self._client.query_points(
                collection_name=self._collection,
                query=models.TextQuery(text=query),
                using=TEXT_INDEX_NAME,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            ),
        )

        return HybridResult(
            dense=[_to_chunk(point.payload) for point in dense_response.points],
            sparse=[_to_chunk(point.payload) for point in sparse_response.points],
        )


def _to_chunk(payload: dict[str, Any]) -> RetrievalChunk:
    """Map a stored point payload back onto the core retrieval contract."""
    return RetrievalChunk(
        chunk_id=payload["chunk_id"],
        package=payload["package"],
        release_version=payload["release_version"],
        version_int=payload["version_int"],
        heading=payload.get("heading", ""),
        text=payload["text"],
        source_url=payload.get("source_url", ""),
    )

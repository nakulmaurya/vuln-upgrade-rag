"""Abstract ports (interfaces) that adapters must implement.

core/ depends only on these Protocols; adapters/ provides the concrete
I/O-bound implementations (OSV HTTP client, Redis cache, Qdrant retriever,
ONNX reranker, LLM router). This keeps core 100% unit-testable with zero I/O.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from depguard.core.models import (
    DependencySpec,
    HybridResult,
    RerankedChunk,
    RetrievalChunk,
    SynthesisResult,
    Vuln,
)


@runtime_checkable
class OSVPort(Protocol):
    """Batched OSV vulnerability lookup for a set of dependencies."""

    async def get_vulnerabilities(self, dependencies: list[DependencySpec]) -> list[Vuln]: ...


@runtime_checkable
class CachePort(Protocol):
    """Cache-aside string cache (e.g. Redis) for OSV records and query responses."""

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_seconds: int = 3600) -> None: ...


@runtime_checkable
class RetrieverPort(Protocol):
    """Hybrid (BM25/sparse + dense) search pre-filtered to the upgrade window."""

    async def hybrid_search(
        self,
        package: str,
        current_version: str,
        target_version: str,
        query: str,
        top_k: int = 20,
    ) -> HybridResult: ...


@runtime_checkable
class RerankerPort(Protocol):
    """CPU cross-encoder reranking of fused candidate chunks."""

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievalChunk],
        top_k: int = 5,
    ) -> list[RerankedChunk]: ...


@runtime_checkable
class LLMPort(Protocol):
    """Bounded synthesis: every returned citation must reference a retrieved chunk_id."""

    async def synthesize_breaking_changes(
        self,
        package: str,
        current_version: str,
        target_version: str,
        chunks: list[RetrievalChunk],
    ) -> SynthesisResult: ...


class LLMUnavailableError(RuntimeError):
    """Raised by an LLMPort implementation when every provider fails."""

"""Pydantic domain contracts for DepGuard.

Part of the pure core layer: this module must never perform I/O
(no httpx, redis, qdrant_client, filesystem, or environment access).
Contracts defined here are shared by core logic, adapters, and the API layer.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["breaking", "deprecation", "behavior_change"]

UpgradeStatus = Literal[
    "UPGRADE_REQUIRED",
    "SAFE",
    "ABSTAINED_NO_EVIDENCE",
    "UNINDEXED_CHANGELOG",
]


class DependencySpec(BaseModel):
    """A single dependency extracted from a manifest."""

    name: str
    current_version: str
    is_pinned: bool


class ParsedManifest(BaseModel):
    """Result of parsing a requirements.txt or pyproject.toml payload."""

    dependencies: list[DependencySpec] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Vuln(BaseModel):
    """A vulnerability record (simplified OSV shape) for one package."""

    vuln_id: str
    package: str
    summary: str = ""
    fixed_versions: list[str] = Field(default_factory=list)


class RetrievalChunk(BaseModel):
    """One changelog chunk retrieved from the version-bounded index."""

    chunk_id: str
    package: str
    release_version: str
    version_int: int
    heading: str = ""
    text: str
    source_url: str


class FusedChunk(BaseModel):
    """A chunk with its Reciprocal Rank Fusion score."""

    chunk: RetrievalChunk
    rrf_score: float


class RerankedChunk(BaseModel):
    """A chunk with its cross-encoder relevance score."""

    chunk: RetrievalChunk
    score: float


class HybridResult(BaseModel):
    """Both retrieval legs for one query, kept separate.

    Fusion is a core concern (``core.fusion.rrf_fuse``): the retriever
    returns raw dense and sparse rankings and never merges them itself.
    """

    dense: list[RetrievalChunk] = Field(default_factory=list)
    sparse: list[RetrievalChunk] = Field(default_factory=list)


class BreakingChangeCitation(BaseModel):
    """A single cited breaking change; chunk_id must exist in retrieved context."""

    summary: str
    chunk_id: str
    release_version: str
    source_url: str
    severity: Severity


class PackageUpgradePlan(BaseModel):
    """Per-package upgrade verdict with cited breaking changes."""

    package: str
    current_version: str
    target_version: str | None
    cve_ids: list[str] = Field(default_factory=list)
    status: UpgradeStatus
    breaking_changes: list[BreakingChangeCitation] = Field(default_factory=list)


class StageTelemetry(BaseModel):
    """Per-stage latency and cost telemetry for one analyze request."""

    request_id: str
    osv_ms: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    cache_hits: int
    estimated_cost_usd: float


class UpgradeReport(BaseModel):
    """Top-level response for POST /v1/analyze."""

    packages: list[PackageUpgradePlan]
    telemetry: StageTelemetry


class SynthesisResult(BaseModel):
    """LLM synthesis output plus usage telemetry.

    Returning usage alongside the citations (instead of exposing mutable
    ``last_usage`` state on the adapter) keeps cost accounting correct when
    several packages are synthesized concurrently.
    """

    citations: list[BreakingChangeCitation] = Field(default_factory=list)
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

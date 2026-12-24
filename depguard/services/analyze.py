"""End-to-end analyze pipeline, depending only on core ports (DESIGN.md §2).

Steps: parse manifest -> batched OSV lookup -> minimal safe target per
vulnerable package -> version-bounded hybrid retrieval -> RRF fusion ->
cross-encoder rerank -> abstention gate -> bounded LLM synthesis ->
citation validation -> UpgradeReport with stage telemetry.

The service performs no I/O itself, so the eval harness (next phase) can
score Recall@5 / Citation Accuracy / Abstention Rate against fake or real
adapters without going through HTTP. ``api/routes.py`` is a thin wrapper.

Status rules:
- SAFE                     no active CVEs (target_version is None)
- UNINDEXED_CHANGELOG      vulnerable, target known, package not in the index
- ABSTAINED_NO_EVIDENCE    vulnerable: no chunks in the version window, all
                           reranked chunks below the threshold, every cited
                           chunk_id was hallucinated, or the LLM layer failed
- UPGRADE_REQUIRED         vulnerable with a target; either the LLM found no
                           breaking changes or at least one valid citation
- A vulnerable package with no known fixed version keeps
  UPGRADE_REQUIRED with ``target_version=None`` and no breaking changes:
  there is no version window to search.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Sequence

from depguard.core.fusion import (
    ABSTENTION_THRESHOLD,
    apply_abstention,
    rrf_fuse,
    validate_citations,
)
from depguard.core.models import (
    DependencySpec,
    PackageUpgradePlan,
    RerankedChunk,
    StageTelemetry,
    UpgradeReport,
    UpgradeStatus,
    Vuln,
)
from depguard.core.parser import normalize_name, parse_manifest
from depguard.core.ports import LLMPort, LLMUnavailableError, OSVPort, RerankerPort, RetrieverPort
from depguard.core.semver_ops import VersionParseError, minimal_target_for_all

# RRF fused candidate window passed to the cross-encoder. Tuned against the
# golden set: 3 keeps both Recall@5 gates above 0.85 while cutting reranker
# CPU ~6.7x versus the original 20-candidate pool (the fused order is strong).
DEFAULT_RERANK_CANDIDATES = 3
DEFAULT_RERANK_TOP_K = 5

# Cross-encoder query facets. The MiniLM ms-marco reranker is QA-trained and
# heavily lexical: a single mixed keyword string scores "Breaking Changes"
# chunks high while collapsing "removed" chunks to ~0 (and vice versa). Each
# candidate is therefore scored against focused facets and keeps its maximum
# score before the 0.35 abstention gate (threshold unchanged).
DEFAULT_RERANK_QUERIES: tuple[str, ...] = (
    "breaking changes",
    "removed",
    "deprecated",
    "backwards incompatible changes",
)


def build_query(package: str, target_version: str) -> str:
    """Retrieval query shared by both hybrid legs.

    Package and target version are already strict Qdrant pre-filters, so the
    query only carries semantic terms. The previous template embedded the
    package name and version, which diluted the QA-trained cross-encoder
    scores; the eval harness tunes this shape against the golden set.
    """
    return "breaking changes removed deprecated incompatible"


def build_rerank_queries() -> tuple[str, ...]:
    """Focused query facets scored against the fused candidate pool."""
    return DEFAULT_RERANK_QUERIES


class AnalyzeService:
    """Orchestrates the full analyze pipeline against injected ports."""

    def __init__(
        self,
        osv: OSVPort,
        retriever: RetrieverPort,
        reranker: RerankerPort,
        llm: LLMPort,
        indexed_packages: Collection[str],
        *,
        abstention_threshold: float = ABSTENTION_THRESHOLD,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        rerank_top_k: int = DEFAULT_RERANK_TOP_K,
        rerank_queries: Sequence[str] = DEFAULT_RERANK_QUERIES,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._osv = osv
        self._retriever = retriever
        self._reranker = reranker
        self._llm = llm
        self._indexed_packages = {normalize_name(name) for name in indexed_packages}
        self._threshold = abstention_threshold
        self._rerank_candidates = rerank_candidates
        self._rerank_top_k = rerank_top_k
        self._rerank_queries = tuple(rerank_queries) or DEFAULT_RERANK_QUERIES
        self._clock = clock

    async def analyze(
        self, filename: str, manifest_text: str, request_id: str
    ) -> UpgradeReport:
        started = self._clock()
        parsed = parse_manifest(filename, manifest_text)
        pinned: list[DependencySpec] = [
            dep
            for dep in parsed.dependencies
            if dep.is_pinned and dep.current_version
        ]

        osv_started = self._clock()
        hits_before = self._cache_hits()
        vulns = await self._osv.get_vulnerabilities(pinned) if pinned else []
        osv_ms = self._elapsed_ms(osv_started)
        cache_hits = self._cache_hits() - hits_before

        vulns_by_package: dict[str, list[Vuln]] = {}
        for vuln in vulns:
            vulns_by_package.setdefault(normalize_name(vuln.package), []).append(vuln)

        plans: list[PackageUpgradePlan] = []
        retrieval_ms = 0.0
        rerank_ms = 0.0
        llm_ms = 0.0
        cost_usd = 0.0

        for dep in pinned:
            package = normalize_name(dep.name)
            package_vulns = vulns_by_package.get(package, [])
            if not package_vulns:
                plans.append(
                    PackageUpgradePlan(
                        package=package,
                        current_version=dep.current_version,
                        target_version=None,
                        status="SAFE",
                    )
                )
                continue

            cve_ids = sorted({vuln.vuln_id for vuln in package_vulns})
            target = self._target_version(dep.current_version, package_vulns)

            if target is None:
                plans.append(
                    PackageUpgradePlan(
                        package=package,
                        current_version=dep.current_version,
                        target_version=None,
                        cve_ids=cve_ids,
                        status="UPGRADE_REQUIRED",
                    )
                )
                continue

            if package not in self._indexed_packages:
                plans.append(
                    PackageUpgradePlan(
                        package=package,
                        current_version=dep.current_version,
                        target_version=target,
                        cve_ids=cve_ids,
                        status="UNINDEXED_CHANGELOG",
                    )
                )
                continue

            query = build_query(package, target)

            retrieval_started = self._clock()
            hybrid = await self._retriever.hybrid_search(
                package,
                dep.current_version,
                target,
                query,
                top_k=self._rerank_candidates,
            )
            retrieval_ms += self._elapsed_ms(retrieval_started)

            fused = rrf_fuse([hybrid.dense, hybrid.sparse])
            candidates = [item.chunk for item in fused[: self._rerank_candidates]]
            if not candidates:
                plans.append(
                    self._abstained(package, dep.current_version, target, cve_ids)
                )
                continue

            rerank_started = self._clock()
            best_by_chunk: dict[str, RerankedChunk] = {}
            for facet_query in self._rerank_queries:
                facet_ranked = await self._reranker.rerank(
                    facet_query, candidates, top_k=len(candidates)
                )
                for item in facet_ranked:
                    current = best_by_chunk.get(item.chunk.chunk_id)
                    if current is None or item.score > current.score:
                        best_by_chunk[item.chunk.chunk_id] = item
            reranked = sorted(
                best_by_chunk.values(),
                key=lambda item: (-item.score, item.chunk.chunk_id),
            )[: self._rerank_top_k]
            rerank_ms += self._elapsed_ms(rerank_started)

            passing = apply_abstention(
                reranked, threshold=self._threshold, top_k=self._rerank_top_k
            )
            if not passing:
                plans.append(
                    self._abstained(package, dep.current_version, target, cve_ids)
                )
                continue

            passing_chunks = [item.chunk for item in passing]
            llm_started = self._clock()
            try:
                synthesis = await self._llm.synthesize_breaking_changes(
                    package, dep.current_version, target, passing_chunks
                )
            except LLMUnavailableError:
                llm_ms += self._elapsed_ms(llm_started)
                plans.append(
                    self._abstained(package, dep.current_version, target, cve_ids)
                )
                continue
            llm_ms += self._elapsed_ms(llm_started)
            cost_usd += synthesis.cost_usd

            validation = validate_citations(
                synthesis.citations, [chunk.chunk_id for chunk in passing_chunks]
            )
            breaking = validation.valid
            if synthesis.citations and not breaking:
                # Every citation was hallucinated: nothing trustworthy to show.
                status: UpgradeStatus = "ABSTAINED_NO_EVIDENCE"
            else:
                status = "UPGRADE_REQUIRED"

            plans.append(
                PackageUpgradePlan(
                    package=package,
                    current_version=dep.current_version,
                    target_version=target,
                    cve_ids=cve_ids,
                    status=status,
                    breaking_changes=breaking,
                )
            )

        total_ms = self._elapsed_ms(started)
        telemetry = StageTelemetry(
            request_id=request_id,
            osv_ms=round(osv_ms, 3),
            retrieval_ms=round(retrieval_ms, 3),
            rerank_ms=round(rerank_ms, 3),
            llm_ms=round(llm_ms, 3),
            total_ms=round(total_ms, 3),
            cache_hits=max(0, cache_hits),
            estimated_cost_usd=round(cost_usd, 8),
        )
        return UpgradeReport(packages=plans, telemetry=telemetry)

    # -- helpers ----------------------------------------------------------

    def _elapsed_ms(self, since: float) -> float:
        return (self._clock() - since) * 1000.0

    def _cache_hits(self) -> int:
        return int(getattr(self._osv, "cache_hits", 0))

    @staticmethod
    def _target_version(current: str, vulns: Sequence[Vuln]) -> str | None:
        try:
            return minimal_target_for_all(
                current, [vuln.fixed_versions for vuln in vulns]
            )
        except VersionParseError:
            return None

    @staticmethod
    def _abstained(
        package: str, current_version: str, target_version: str, cve_ids: list[str]
    ) -> PackageUpgradePlan:
        return PackageUpgradePlan(
            package=package,
            current_version=current_version,
            target_version=target_version,
            cve_ids=cve_ids,
            status="ABSTAINED_NO_EVIDENCE",
        )


__all__ = [
    "AnalyzeService",
    "DEFAULT_RERANK_QUERIES",
    "build_query",
    "build_rerank_queries",
]

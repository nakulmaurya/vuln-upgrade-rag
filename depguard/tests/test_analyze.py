"""Tests for services/analyze.py with in-memory fake ports (no I/O)."""

import pytest

from depguard.core.fusion import ABSTENTION_THRESHOLD
from depguard.core.models import (
    BreakingChangeCitation,
    HybridResult,
    RerankedChunk,
    RetrievalChunk,
    SynthesisResult,
    Vuln,
)
from depguard.core.parser import normalize_name
from depguard.core.ports import (
    LLMPort,
    LLMUnavailableError,
    OSVPort,
    RerankerPort,
    RetrieverPort,
)
from depguard.services.analyze import (
    DEFAULT_RERANK_QUERIES,
    AnalyzeService,
    build_query,
    build_rerank_queries,
)


class FakeOSV:
    def __init__(self, vulns=None, hits_per_call=0, start_hits=0):
        self.vulns = list(vulns or [])
        self.hits_per_call = hits_per_call
        self.cache_hits = start_hits
        self.calls = []

    async def get_vulnerabilities(self, dependencies):
        self.calls.append(list(dependencies))
        self.cache_hits += self.hits_per_call
        names = {
            normalize_name(dep.name)
            for dep in dependencies
            if dep.is_pinned and dep.current_version
        }
        return [v for v in self.vulns if normalize_name(v.package) in names]


class FakeRetriever:
    def __init__(self, result=None):
        self.result = result or HybridResult()
        self.calls = []

    async def hybrid_search(
        self, package, current_version, target_version, query, top_k=20
    ):
        self.calls.append(
            {
                "package": package,
                "current": current_version,
                "target": target_version,
                "query": query,
                "top_k": top_k,
            }
        )
        return self.result


class FakeReranker:
    def __init__(self, score=0.9, score_by_query=None):
        self.score = score
        self.score_by_query = score_by_query or {}
        self.calls = []
        self.queries = []

    async def rerank(self, query, chunks, top_k=5):
        self.calls.append([c.chunk_id for c in chunks])
        self.queries.append(query)
        score = self.score_by_query.get(query, self.score)
        return [RerankedChunk(chunk=chunk, score=score) for chunk in chunks[:top_k]]


class FakeLLM:
    def __init__(self, citations=None, error=None, cost=0.001):
        self.citations = citations
        self.error = error
        self.cost = cost
        self.calls = []

    async def synthesize_breaking_changes(
        self, package, current_version, target_version, chunks
    ):
        self.calls.append(
            {
                "package": package,
                "current": current_version,
                "target": target_version,
                "chunk_ids": [c.chunk_id for c in chunks],
            }
        )
        if self.error is not None:
            raise self.error
        if self.citations is not None:
            citations = self.citations
        else:
            first = chunks[0]
            citations = [
                BreakingChangeCitation(
                    summary="Use transport= instead of app=.",
                    chunk_id=first.chunk_id,
                    release_version=first.release_version,
                    source_url=first.source_url,
                    severity="deprecation",
                )
            ]
        return SynthesisResult(
            citations=citations,
            provider="fake",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=self.cost,
        )


def make_chunk(
    chunk_id="c1", package="httpx", release_version="0.25.0"
) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        package=package,
        release_version=release_version,
        version_int=25_000,
        heading="Deprecations",
        text="Deprecations\n\nThe app argument is deprecated.",
        source_url="https://example.test/release",
    )


def make_service(
    *,
    vulns=None,
    retriever=None,
    reranker=None,
    llm=None,
    indexed=("httpx",),
    hits_per_call=0,
    start_hits=0,
):
    osv = FakeOSV(vulns, hits_per_call=hits_per_call, start_hits=start_hits)
    retriever = retriever or FakeRetriever()
    reranker = reranker or FakeReranker()
    llm = llm or FakeLLM()
    service = AnalyzeService(
        osv, retriever, reranker, llm, set(indexed), clock=_counter_clock()
    )
    return service, osv, retriever, reranker, llm


def _counter_clock():
    state = {"now": 0.0}

    def clock():
        state["now"] += 0.001
        return state["now"]

    return clock


def test_ports_are_satisfied_by_the_fakes():
    service, osv, retriever, reranker, llm = make_service()
    assert isinstance(osv, OSVPort)
    assert isinstance(retriever, RetrieverPort)
    assert isinstance(reranker, RerankerPort)
    assert isinstance(llm, LLMPort)


async def test_safe_packages_skip_retrieval_and_llm():
    service, _osv, retriever, reranker, llm = make_service()
    report = await service.analyze(
        "requirements.txt", "requests==2.31.0\nflask==3.0.0\n", "req-1"
    )

    assert [p.status for p in report.packages] == ["SAFE", "SAFE"]
    assert all(p.target_version is None for p in report.packages)
    assert all(p.cve_ids == [] for p in report.packages)
    assert retriever.calls == []
    assert reranker.calls == []
    assert llm.calls == []
    assert report.telemetry.request_id == "req-1"


async def test_upgrade_required_with_valid_citation():
    chunk = make_chunk()
    retriever = FakeRetriever(HybridResult(dense=[chunk], sparse=[chunk]))
    service, _osv, retriever, reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=retriever,
        reranker=FakeReranker(score=0.9),
    )

    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-2")

    (plan,) = report.packages
    assert plan.status == "UPGRADE_REQUIRED"
    assert plan.package == "httpx"
    assert plan.current_version == "0.24.0"
    assert plan.target_version == "0.25.0"
    assert plan.cve_ids == ["GHSA-1"]
    assert len(plan.breaking_changes) == 1
    assert plan.breaking_changes[0].chunk_id == "c1"

    # Retrieval used the strict window and the shared keyword query.
    call = retriever.calls[0]
    assert (call["package"], call["current"], call["target"]) == (
        "httpx",
        "0.24.0",
        "0.25.0",
    )
    assert call["query"] == build_query("httpx", "0.25.0")
    assert llm.calls[0]["chunk_ids"] == ["c1"]
    assert report.telemetry.estimated_cost_usd == pytest.approx(0.001)


async def test_multiple_cves_target_resolves_all():
    service, *_ = make_service(
        vulns=[
            Vuln(vuln_id="CVE-A", package="httpx", fixed_versions=["0.26.0"]),
            Vuln(vuln_id="CVE-B", package="httpx", fixed_versions=["0.30.0"]),
        ]
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-3")
    (plan,) = report.packages
    assert plan.target_version == "0.30.0"
    assert plan.cve_ids == ["CVE-A", "CVE-B"]


async def test_unfixed_cve_has_no_target_and_skips_retrieval():
    retriever = FakeRetriever()
    service, _osv, retriever, reranker, llm = make_service(
        vulns=[
            Vuln(vuln_id="CVE-A", package="httpx", fixed_versions=["0.26.0"]),
            Vuln(vuln_id="CVE-B", package="httpx", fixed_versions=[]),
        ],
        retriever=retriever,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-4")
    (plan,) = report.packages
    assert plan.status == "UPGRADE_REQUIRED"
    assert plan.target_version is None
    assert plan.breaking_changes == []
    assert retriever.calls == []
    assert llm.calls == []


async def test_below_threshold_abstains_without_calling_llm():
    chunk = make_chunk()
    retriever = FakeRetriever(HybridResult(dense=[chunk], sparse=[chunk]))
    llm = FakeLLM()
    service, _osv, retriever, reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=retriever,
        reranker=FakeReranker(score=0.2),
        llm=llm,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-5")
    (plan,) = report.packages
    assert plan.status == "ABSTAINED_NO_EVIDENCE"
    assert plan.target_version == "0.25.0"
    assert llm.calls == []  # abstention gate skips the LLM entirely
    assert reranker.queries == list(DEFAULT_RERANK_QUERIES)
    assert len(reranker.calls) == len(DEFAULT_RERANK_QUERIES)
    assert all(ids == ["c1"] for ids in reranker.calls)


async def test_empty_retrieval_abstains_and_skips_reranker():
    reranker = FakeReranker()
    service, _osv, _retriever, reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult()),
        reranker=reranker,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-6")
    (plan,) = report.packages
    assert plan.status == "ABSTAINED_NO_EVIDENCE"
    assert reranker.calls == []
    assert llm.calls == []


async def test_all_hallucinated_citations_abstain():
    chunk = make_chunk("c1")
    fake_citation = BreakingChangeCitation(
        summary="Invented change",
        chunk_id="not-a-real-id",
        release_version="0.25.0",
        source_url="https://example.test/release",
        severity="breaking",
    )
    service, _osv, _retriever, _reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        llm=FakeLLM(citations=[fake_citation]),
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-7")
    (plan,) = report.packages
    assert plan.status == "ABSTAINED_NO_EVIDENCE"
    assert plan.breaking_changes == []
    assert len(llm.calls) == 1


async def test_mixed_valid_and_hallucinated_keeps_only_valid():
    chunk = make_chunk("c1")
    valid = BreakingChangeCitation(
        summary="Real change",
        chunk_id="c1",
        release_version="0.25.0",
        source_url="https://example.test/release",
        severity="breaking",
    )
    fake = BreakingChangeCitation(
        summary="Invented change",
        chunk_id="zzz",
        release_version="0.25.0",
        source_url="https://example.test/release",
        severity="breaking",
    )
    service, *_ = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        llm=FakeLLM(citations=[valid, fake]),
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-8")
    (plan,) = report.packages
    assert plan.status == "UPGRADE_REQUIRED"
    assert [c.chunk_id for c in plan.breaking_changes] == ["c1"]


async def test_llm_failure_abstains_instead_of_crashing():
    chunk = make_chunk("c1")
    service, *_ = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        llm=FakeLLM(error=LLMUnavailableError("all providers down")),
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-9")
    (plan,) = report.packages
    assert plan.status == "ABSTAINED_NO_EVIDENCE"
    assert plan.target_version == "0.25.0"


async def test_unindexed_package_reports_unindexed_without_retrieval():
    retriever = FakeRetriever()
    service, _osv, retriever, reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=retriever,
        indexed=(),
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-10")
    (plan,) = report.packages
    assert plan.status == "UNINDEXED_CHANGELOG"
    assert plan.target_version == "0.25.0"
    assert plan.cve_ids == ["GHSA-1"]
    assert retriever.calls == []
    assert llm.calls == []


async def test_llm_empty_breaking_changes_is_upgrade_required():
    chunk = make_chunk("c1")
    service, *_ = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        llm=FakeLLM(citations=[]),
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-11")
    (plan,) = report.packages
    assert plan.status == "UPGRADE_REQUIRED"
    assert plan.breaking_changes == []


async def test_unpinned_dependency_is_not_planned():
    service, osv, retriever, _reranker, llm = make_service()
    report = await service.analyze("requirements.txt", "httpx>=0.24.0\n", "req-12")
    assert report.packages == []
    assert osv.calls == []  # nothing pinned: OSV is never called
    assert retriever.calls == []
    assert llm.calls == []


async def test_telemetry_delta_cache_hits_and_timings():
    chunk = make_chunk("c1")
    service, _osv, _retriever, _reranker, _llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        hits_per_call=2,
        start_hits=5,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-13")
    telemetry = report.telemetry
    assert telemetry.cache_hits == 2  # delta, not the cumulative counter
    assert telemetry.total_ms >= telemetry.osv_ms + telemetry.retrieval_ms
    assert telemetry.llm_ms > 0
    assert telemetry.rerank_ms > 0
    assert telemetry.total_ms > 0


async def test_report_preserves_manifest_order():
    chunk = make_chunk("c1")
    service, *_ = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk], sparse=[])),
        indexed=("httpx", "flask"),
    )
    report = await service.analyze(
        "requirements.txt",
        "flask==3.0.0\nhttpx==0.24.0\nrequests==2.31.0\n",
        "req-14",
    )
    assert [p.package for p in report.packages] == ["flask", "httpx", "requests"]
    assert [p.status for p in report.packages] == [
        "SAFE",
        "UPGRADE_REQUIRED",
        "SAFE",
    ]


def test_build_query_is_semantic_terms_only():
    query = build_query("httpx", "0.25.0")
    # Package and version are strict Qdrant pre-filters, not query terms.
    assert "httpx" not in query and "0.25.0" not in query
    assert "breaking changes" in query
    assert "deprecated" in query


def test_build_rerank_queries_returns_focused_facets():
    facets = build_rerank_queries()
    assert facets == DEFAULT_RERANK_QUERIES
    assert len(facets) >= 2
    assert "breaking changes" in facets
    assert all(facet and facet == facet.strip().lower() for facet in facets)


class _FacetScoringReranker:
    """Scores each chunk only against its matching facet query."""

    def __init__(self, facet_scores):
        self.facet_scores = facet_scores
        self.calls = []

    async def rerank(self, query, chunks, top_k=5):
        self.calls.append((query, [c.chunk_id for c in chunks]))
        scored = [
            RerankedChunk(chunk=chunk, score=self.facet_scores[query].get(chunk.chunk_id, 0.0))
            for chunk in chunks
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[:top_k]


async def test_multi_facet_rerank_keeps_max_score_per_chunk():
    removed_chunk = make_chunk("removed-1")
    deprecated_chunk = make_chunk("deprecated-1")
    reranker = _FacetScoringReranker(
        {
            "breaking changes": {},
            "removed": {"removed-1": 0.8, "deprecated-1": 0.05},
            "deprecated": {"deprecated-1": 0.6, "removed-1": 0.4},
            "backwards incompatible changes": {},
        }
    )
    service, _osv, _retriever, _reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[removed_chunk, deprecated_chunk])),
        reranker=reranker,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-15")
    (plan,) = report.packages
    assert plan.status == "UPGRADE_REQUIRED"
    assert [call[0] for call in reranker.calls] == list(DEFAULT_RERANK_QUERIES)
    # Post-gate context is ordered by each chunk's best facet score.
    assert llm.calls[0]["chunk_ids"] == ["removed-1", "deprecated-1"]


async def test_multi_facet_all_below_threshold_abstains():
    chunk = make_chunk("low-1")
    reranker = _FacetScoringReranker(
        {
            "breaking changes": {"low-1": 0.2},
            "removed": {"low-1": 0.34},
            "deprecated": {"low-1": 0.1},
            "backwards incompatible changes": {"low-1": 0.33},
        }
    )
    service, _osv, _retriever, _reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[chunk])),
        reranker=reranker,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-16")
    (plan,) = report.packages
    assert plan.status == "ABSTAINED_NO_EVIDENCE"
    assert llm.calls == []


async def test_multi_facet_dedupes_and_tie_breaks_by_chunk_id():
    b_tie = make_chunk("b-tie")
    a_tie = make_chunk("a-tie")
    reranker = _FacetScoringReranker(
        {
            "breaking changes": {"b-tie": 0.7, "a-tie": 0.7},
            "removed": {"a-tie": 0.5, "b-tie": 0.2},
            "deprecated": {"a-tie": 0.1, "b-tie": 0.1},
            "backwards incompatible changes": {"a-tie": 0.3, "b-tie": 0.4},
        }
    )
    # Both chunks arrive through both retrieval legs; fusion and the merge
    # must keep one entry per chunk_id.
    retriever = FakeRetriever(HybridResult(dense=[b_tie, a_tie], sparse=[a_tie, b_tie]))
    service, _osv, _retriever, _reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=retriever,
        reranker=reranker,
    )
    await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-17")

    # Equal best scores (0.7) fall back to chunk_id ascending, no duplicates.
    assert llm.calls[0]["chunk_ids"] == ["a-tie", "b-tie"]
    assert len(set(llm.calls[0]["chunk_ids"])) == 2


async def test_any_single_facet_at_threshold_passes_gate():
    passing = make_chunk("pass-1")
    blocked = make_chunk("fail-1")
    reranker = _FacetScoringReranker(
        {
            "breaking changes": {"pass-1": 0.10, "fail-1": 0.10},
            # Exact threshold on one facet is enough for this chunk.
            "removed": {"pass-1": ABSTENTION_THRESHOLD, "fail-1": 0.34},
            "deprecated": {"pass-1": 0.20, "fail-1": 0.20},
            "backwards incompatible changes": {"pass-1": 0.34, "fail-1": 0.33},
        }
    )
    service, _osv, _retriever, _reranker, llm = make_service(
        vulns=[Vuln(vuln_id="GHSA-1", package="httpx", fixed_versions=["0.25.0"])],
        retriever=FakeRetriever(HybridResult(dense=[passing, blocked])),
        reranker=reranker,
    )
    report = await service.analyze("requirements.txt", "httpx==0.24.0\n", "req-18")
    (plan,) = report.packages

    assert ABSTENTION_THRESHOLD == 0.35
    assert plan.status == "UPGRADE_REQUIRED"
    # Only the chunk clearing the gate on any facet reaches the LLM.
    assert llm.calls[0]["chunk_ids"] == ["pass-1"]
    assert [call[0] for call in reranker.calls] == list(DEFAULT_RERANK_QUERIES)

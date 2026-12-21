"""Focused tests for evaluate_cases wiring with fake retrieval/rerank ports.

Golden-set artifact and metric unit tests live in ``test_evals.py``; these
tests pin what the eval harness records for a case now that the analyze
service scores every candidate against several focused rerank facets.
"""

from __future__ import annotations

from depguard.core.models import HybridResult, RerankedChunk, RetrievalChunk
from depguard.evals.run_evals import (
    CaseResult,
    Gates,
    GoldenCase,
    GoldenSet,
    StubLLM,
    check_gates,
    compute_metrics,
    evaluate_cases,
    recall_at_k,
)
from depguard.services.analyze import (
    DEFAULT_RERANK_QUERIES,
    DEFAULT_RERANK_TOP_K,
    build_query,
)


def _chunk(chunk_id: str, package: str, version: str) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        package=package,
        release_version=version,
        version_int=25_000,
        heading="Breaking Changes",
        text=f"content for {chunk_id}",
        source_url=f"https://example.test/{package}/{version}",
    )


class _FakeRetriever:
    def __init__(self, results: dict[str, HybridResult]):
        self.results = results
        self.calls: list[dict[str, object]] = []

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
        return self.results.get(package, HybridResult())


class _FacetReranker:
    """Scores each chunk against the facet query via a lookup table."""

    def __init__(self, scores: dict[str, dict[str, float]]):
        self.scores = scores
        self.calls: list[dict[str, object]] = []

    async def rerank(self, query, chunks, top_k=5):
        self.calls.append(
            {"query": query, "candidate_ids": [c.chunk_id for c in chunks]}
        )
        scored = [
            RerankedChunk(
                chunk=chunk,
                score=self.scores.get(query, {}).get(chunk.chunk_id, 0.0),
            )
            for chunk in chunks
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[:top_k]


def _golden(cases: list[GoldenCase], indexed: list[str], gates: Gates | None = None):
    return GoldenSet(
        indexed_packages=indexed,
        gates=gates or Gates(),
        cases=cases,
        description="focused evaluate_cases test",
    )


async def test_evaluate_cases_merges_facets_and_post_gate_matches_llm_context():
    x2 = _chunk("x2", "httpx", "0.25.0")
    x1 = _chunk("x1", "httpx", "0.25.0")
    x3 = _chunk("x3", "httpx", "0.25.0")
    retriever = _FakeRetriever(
        {"httpx": HybridResult(dense=[x2, x1, x3], sparse=[])}
    )
    reranker = _FacetReranker(
        {
            "breaking changes": {"x2": 0.30, "x1": 0.40, "x3": 0.34},
            "removed": {"x2": 0.92, "x1": 0.45, "x3": 0.05},
            "deprecated": {"x2": 0.10, "x1": 0.88, "x3": 0.20},
            "backwards incompatible changes": {"x2": 0.60, "x1": 0.20, "x3": 0.34},
        }
    )
    golden = _golden(
        [
            GoldenCase(
                id="b1",
                kind="breaking",
                package="httpx",
                current_version="0.24.0",
                target_version="0.25.0",
                expected_status="UPGRADE_REQUIRED",
                expected_chunk_ids=["x1"],
            )
        ],
        ["httpx"],
    )
    llms: list[StubLLM] = []

    def llm_factory() -> StubLLM:
        llm = StubLLM()
        llms.append(llm)
        return llm

    report = await evaluate_cases(
        golden, retriever=retriever, reranker=reranker, llm_factory=llm_factory
    )

    # Reranker ran once per facet over the same fused candidates.
    assert [call["query"] for call in reranker.calls] == list(DEFAULT_RERANK_QUERIES)
    assert all(
        call["candidate_ids"] == ["x2", "x1", "x3"] for call in reranker.calls
    )

    (case,) = report.cases
    # Best score per chunk across facets wins; gate then drops x3 (0.34).
    assert case.pre_gate_chunk_ids == ["x2", "x1", "x3"]
    assert case.pre_gate_scores == {"x2": 0.92, "x1": 0.88, "x3": 0.34}
    assert case.post_gate_chunk_ids == ["x2", "x1"]
    assert case.post_gate_scores == {"x2": 0.92, "x1": 0.88}
    assert case.post_gate_chunk_ids == llms[0].calls[0]["chunk_ids"]
    assert case.pre_gate_recall == 1.0
    assert case.post_gate_recall == 1.0
    assert case.actual_status == "UPGRADE_REQUIRED"
    assert case.status_ok is True
    assert case.abstained is False
    assert case.candidate_chunk_ids == ["x2", "x1", "x3"]
    assert case.query == build_query("httpx", "0.25.0")
    assert case.query == retriever.calls[0]["query"]
    assert case.post_gate_chunk_ids == case.post_gate_chunk_ids[:DEFAULT_RERANK_TOP_K]


async def test_evaluate_cases_counts_abstention_for_below_threshold_clean_case():
    low = _chunk("low-1", "flask", "2.1.0")
    high = _chunk("high-1", "click", "8.1.0")
    retriever = _FakeRetriever(
        {
            "flask": HybridResult(dense=[low]),
            "click": HybridResult(dense=[high]),
        }
    )
    reranker = _FacetReranker(
        {
            "breaking changes": {"low-1": 0.20, "high-1": 0.90},
            "removed": {"low-1": 0.34, "high-1": 0.10},
            "deprecated": {"low-1": 0.10, "high-1": 0.10},
            "backwards incompatible changes": {"low-1": 0.33, "high-1": 0.10},
        }
    )
    golden = _golden(
        [
            GoldenCase(
                id="c1",
                kind="clean",
                package="flask",
                current_version="2.0.0",
                target_version="2.1.0",
                expected_status="ABSTAINED_NO_EVIDENCE",
            ),
            GoldenCase(
                id="c2",
                kind="clean",
                package="click",
                current_version="8.0.0",
                target_version="8.1.0",
                expected_status="ABSTAINED_NO_EVIDENCE",
            ),
        ],
        ["flask", "click"],
    )
    llms: list[StubLLM] = []

    def llm_factory() -> StubLLM:
        llm = StubLLM()
        llms.append(llm)
        return llm

    report = await evaluate_cases(
        golden, retriever=retriever, reranker=reranker, llm_factory=llm_factory
    )

    by_id = {case.id: case for case in report.cases}
    abstained = by_id["c1"]
    # Pre-gate still records the below-threshold chunk; the gate blocks it.
    assert abstained.pre_gate_chunk_ids == ["low-1"]
    assert abstained.pre_gate_scores == {"low-1": 0.34}
    assert abstained.post_gate_chunk_ids == []
    assert abstained.post_gate_scores == {}
    assert abstained.abstained is True
    assert abstained.actual_status == "ABSTAINED_NO_EVIDENCE"
    assert abstained.status_ok is True
    assert abstained.pre_gate_recall is None
    assert abstained.post_gate_recall is None

    # The clean chunk above threshold reaches the LLM (a false positive).
    passed = by_id["c2"]
    assert passed.post_gate_chunk_ids == ["high-1"]
    assert passed.abstained is False
    assert passed.actual_status == "UPGRADE_REQUIRED"
    assert passed.status_ok is False

    # Only one of the two clean cases abstained: strict counting.
    assert report.metrics["clean_cases"] == 2
    assert report.metrics["clean_abstained"] == 1
    assert report.metrics["abstention_precision"] == 0.5
    assert report.gates["abstention_precision"] is False
    assert report.passed is False


def _case_result(
    *,
    kind: str,
    pre: float | None,
    post: float | None,
    status: str,
    citations: int = 0,
    invalid: int = 0,
) -> CaseResult:
    return CaseResult(
        id="r",
        kind=kind,
        package="httpx",
        current_version="0.24.0",
        target_version="0.25.0",
        expected_status=(
            "UPGRADE_REQUIRED" if kind == "breaking" else "ABSTAINED_NO_EVIDENCE"
        ),
        actual_status=status,
        expected_chunk_ids=["a"] if kind == "breaking" else [],
        pre_gate_chunk_ids=["a"],
        pre_gate_scores={"a": 0.9},
        post_gate_chunk_ids=["a"] if post else [],
        post_gate_scores={"a": 0.9} if post else {},
        candidate_chunk_ids=["a"],
        query="breaking changes removed deprecated incompatible",
        pre_gate_recall=pre,
        post_gate_recall=post,
        abstained=status != "UPGRADE_REQUIRED",
        status_ok=True,
        missing_expected_ids=[],
        citation_count=citations,
        invalid_citation_count=invalid,
    )


def test_recall_compute_metrics_and_check_gates_basics():
    assert recall_at_k(["a", "b"], ["a", "x", "b"]) == 1.0
    assert recall_at_k(["a", "b"], ["a", "x"]) == 0.5
    assert recall_at_k(["a"], ["x", "a"], k=1) == 0.0
    assert recall_at_k(["a"], ["x", "a"], k=2) == 1.0
    assert recall_at_k([], ["a"]) == 1.0

    results = [
        _case_result(
            kind="breaking",
            pre=1.0,
            post=0.5,
            status="UPGRADE_REQUIRED",
            citations=2,
            invalid=1,
        ),
        _case_result(
            kind="clean",
            pre=None,
            post=None,
            status="ABSTAINED_NO_EVIDENCE",
        ),
    ]
    metrics = compute_metrics(results)
    assert metrics["breaking_cases"] == 1
    assert metrics["clean_cases"] == 1
    assert metrics["pre_gate_recall_at_5"] == 1.0
    assert metrics["post_gate_recall_at_5"] == 0.5
    assert metrics["abstention_precision"] == 1.0
    assert metrics["citation_validity_rate"] == 0.5
    assert metrics["breaking_pre_gate_perfect"] == 1
    assert metrics["breaking_post_gate_perfect"] == 0
    assert metrics["clean_abstained"] == 1
    assert metrics["citations_returned"] == 2

    gates = check_gates(metrics, Gates())
    assert gates == {
        "pre_gate_recall_at_5": True,
        "post_gate_recall_at_5": False,
        "abstention_precision": True,
        "citation_validity_rate": False,
    }

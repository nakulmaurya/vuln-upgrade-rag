"""Tests for the offline eval harness and golden-set builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from depguard.core.models import (
    HybridResult,
    RerankedChunk,
    RetrievalChunk,
)
from depguard.evals.build_golden_set import (
    build_golden_set,
    load_fixture_records,
    validate_against_fixture,
    validate_counts,
)
from depguard.evals.run_evals import (
    CaseOSV,
    CaseResult,
    Gates,
    GoldenCase,
    GoldenSet,
    StubLLM,
    check_gates,
    compute_metrics,
    evaluate_cases,
    format_markdown,
    load_golden_set,
    recall_at_k,
)
from depguard.services.analyze import (
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_RERANK_QUERIES,
    build_query,
)

REPO_EVALS = Path(__file__).resolve().parents[1] / "evals"
GOLDEN_PATH = REPO_EVALS / "golden_set.json"
CORPUS_DIR = REPO_EVALS / "fixture_corpus"


# --------------------------------------------------------------------------
# Golden set committed artifact
# --------------------------------------------------------------------------


class TestGoldenSetArtifact:
    def test_loads_50_cases_with_30_20_split(self):
        golden = load_golden_set(GOLDEN_PATH)
        assert len(golden.cases) == 50
        kinds = [case.kind for case in golden.cases]
        assert kinds.count("breaking") == 30
        assert kinds.count("clean") + kinds.count("unanswerable") == 20
        assert len(golden.indexed_packages) == 19
        assert len({case.id for case in golden.cases}) == 50

    def test_every_case_uses_an_indexed_package(self):
        golden = load_golden_set(GOLDEN_PATH)
        indexed = set(golden.indexed_packages)
        assert {case.package for case in golden.cases} <= indexed
        assert {case.package for case in golden.cases} == indexed

    def test_gates_match_design_thresholds(self):
        golden = load_golden_set(GOLDEN_PATH)
        assert golden.gates.pre_gate_recall_at_5 == 0.85
        assert golden.gates.post_gate_recall_at_5 == 0.85
        assert golden.gates.abstention_precision == 0.90
        assert golden.gates.citation_validity_rate == 1.0

    def test_rebuild_is_deterministic_and_matches_fixture_corpus(self):
        rebuilt = GoldenSet.model_validate(build_golden_set(CORPUS_DIR))
        on_disk = load_golden_set(GOLDEN_PATH)
        assert rebuilt.model_dump() == on_disk.model_dump()
        assert validate_against_fixture(GOLDEN_PATH, CORPUS_DIR) == []

    def test_validate_against_fixture_detects_stale_file(self, tmp_path):
        stale = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        stale["cases"][0]["expected_chunk_ids"] = ["0000000000000000"]
        stale_path = tmp_path / "golden_set.json"
        stale_path.write_text(json.dumps(stale), encoding="utf-8")
        errors = validate_against_fixture(stale_path, CORPUS_DIR)
        assert any("stale" in error for error in errors)

    def test_all_breaking_expected_chunks_exist_in_indexed_corpus(self):
        golden = load_golden_set(GOLDEN_PATH)
        records = load_fixture_records(CORPUS_DIR)
        names = set(records)
        for case in golden.cases:
            assert case.package in names
            if case.kind != "breaking":
                continue
            rows = [
                row
                for row in records[case.package]
                if row["version"] == case.target_version
            ]
            assert rows, f"missing target release {case.id}"
            assert case.expected_chunk_ids

    def test_counts_validator(self):
        golden = load_golden_set(GOLDEN_PATH)
        assert validate_counts(golden) == []
        shrunk = golden.model_copy(update={"cases": golden.cases[:49]})
        assert validate_counts(shrunk)


# --------------------------------------------------------------------------
# Schema validation
# --------------------------------------------------------------------------


class TestSchemaValidation:
    def test_breaking_requires_expected_chunks(self):
        with pytest.raises(ValueError, match="at least one expected chunk"):
            GoldenCase(
                id="x",
                kind="breaking",
                package="httpx",
                current_version="0.24.0",
                target_version="0.25.0",
                expected_status="UPGRADE_REQUIRED",
                expected_chunk_ids=[],
            )

    def test_clean_rejects_expected_chunks(self):
        with pytest.raises(ValueError, match="must not expect chunks"):
            GoldenCase(
                id="x",
                kind="clean",
                package="httpx",
                current_version="0.24.0",
                target_version="0.25.0",
                expected_status="ABSTAINED_NO_EVIDENCE",
                expected_chunk_ids=["c1"],
            )

    def test_duplicate_case_ids_rejected(self):
        case = {
            "id": "dup",
            "kind": "clean",
            "package": "httpx",
            "current_version": "0.24.0",
            "target_version": "0.25.0",
            "expected_status": "ABSTAINED_NO_EVIDENCE",
        }
        with pytest.raises(ValueError, match="unique"):
            GoldenSet(indexed_packages=["httpx"], cases=[case, case])

    def test_package_must_be_indexed(self):
        with pytest.raises(ValueError, match="outside indexed_packages"):
            GoldenSet(
                indexed_packages=["httpx"],
                cases=[
                    {
                        "id": "c",
                        "kind": "clean",
                        "package": "flask",
                        "current_version": "2.0.0",
                        "target_version": "2.1.0",
                        "expected_status": "ABSTAINED_NO_EVIDENCE",
                    }
                ],
            )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


class TestRecall:
    def test_perfect_recall(self):
        assert recall_at_k(["a", "b"], ["a", "b", "c"]) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "b"], ["a", "c", "d"]) == 0.5

    def test_respects_k_cutoff(self):
        retrieved = ["x", "y", "z", "w", "v", "a"]
        assert recall_at_k(["a"], retrieved, k=5) == 0.0
        assert recall_at_k(["a"], retrieved, k=6) == 1.0

    def test_empty_expectation(self):
        assert recall_at_k([], ["a"]) == 1.0


def _result(
    *,
    kind: str = "breaking",
    pre: float | None = 1.0,
    post: float | None = 1.0,
    status: str = "UPGRADE_REQUIRED",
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
        post_gate_chunk_ids=["a"],
        post_gate_scores={"a": 0.9},
        candidate_chunk_ids=["a"],
        query="removed",
        pre_gate_recall=pre,
        post_gate_recall=post,
        abstained=status != "UPGRADE_REQUIRED",
        status_ok=True,
        missing_expected_ids=[],
        citation_count=citations,
        invalid_citation_count=invalid,
    )


class TestMetricsAndGates:
    def test_strict_abstention_counts_gate_pass_as_false_positive(self):
        results = [
            _result(kind="clean", pre=None, post=None, status="ABSTAINED_NO_EVIDENCE"),
            _result(kind="clean", pre=None, post=None, status="UNINDEXED_CHANGELOG"),
            _result(kind="unanswerable", pre=None, post=None, status="UPGRADE_REQUIRED"),
            _result(kind="clean", pre=None, post=None, status="UPGRADE_REQUIRED"),
        ]
        metrics = compute_metrics(results)
        assert metrics["abstention_precision"] == 0.5
        assert metrics["clean_abstained"] == 2

    def test_breaking_recall_means(self):
        results = [
            _result(pre=1.0, post=1.0),
            _result(pre=0.5, post=0.0),
        ]
        metrics = compute_metrics(results)
        assert metrics["pre_gate_recall_at_5"] == 0.75
        assert metrics["post_gate_recall_at_5"] == 0.5
        assert metrics["breaking_pre_gate_perfect"] == 1

    def test_citation_validity(self):
        metrics = compute_metrics(
            [_result(citations=3, invalid=1), _result(citations=1, invalid=0)]
        )
        assert metrics["citation_validity_rate"] == 0.75

    def test_no_citations_is_vacuously_valid(self):
        assert compute_metrics([_result()])["citation_validity_rate"] == 1.0

    def test_check_gates_boundary(self):
        metrics = {
            "pre_gate_recall_at_5": 0.85,
            "post_gate_recall_at_5": 0.84,
            "abstention_precision": 0.90,
            "citation_validity_rate": 1.0,
        }
        gates = check_gates(metrics, Gates())
        assert gates == {
            "pre_gate_recall_at_5": True,
            "post_gate_recall_at_5": False,
            "abstention_precision": True,
            "citation_validity_rate": True,
        }


# --------------------------------------------------------------------------
# Harness wiring with fakes
# --------------------------------------------------------------------------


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
    def __init__(self, scores: dict[str, dict[str, float]]):
        self.scores = scores
        self.queries: list[str] = []

    async def rerank(self, query, chunks, top_k=5):
        self.queries.append(query)
        scored = [
            RerankedChunk(
                chunk=chunk,
                score=self.scores.get(query, {}).get(chunk.chunk_id, 0.0),
            )
            for chunk in chunks
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[:top_k]


class _FacetAwareRetriever:
    def __init__(self, results: dict[str, HybridResult]):
        self.results = results

    async def hybrid_search(self, package, current, target, query, top_k=20):
        return self.results[package]


def _small_golden(*, gates: Gates | None = None) -> GoldenSet:
    cases = [
        GoldenCase(
            id="b1",
            kind="breaking",
            package="httpx",
            current_version="0.24.0",
            target_version="0.25.0",
            expected_status="UPGRADE_REQUIRED",
            expected_chunk_ids=["a1"],
        ),
        GoldenCase(
            id="c1",
            kind="clean",
            package="flask",
            current_version="2.0.0",
            target_version="2.1.0",
            expected_status="ABSTAINED_NO_EVIDENCE",
        ),
        GoldenCase(
            id="u1",
            kind="unanswerable",
            package="click",
            current_version="8.0.0",
            target_version="8.1.0",
            expected_status="ABSTAINED_NO_EVIDENCE",
        ),
    ]
    return GoldenSet(
        indexed_packages=["flask", "httpx", "click"],
        gates=gates or Gates(),
        cases=cases,
        description="test",
    )


async def test_evaluate_cases_merges_facets_and_passes_gates():
    a1 = _chunk("a1", "httpx", "0.25.0")
    a2 = _chunk("a2", "httpx", "0.25.0")
    clean1 = _chunk("clean1", "flask", "2.1.0")
    retriever = _FakeRetriever(
        {
            "httpx": HybridResult(dense=[a1, a2], sparse=[a1, a2]),
            "flask": HybridResult(dense=[clean1], sparse=[clean1]),
            "click": HybridResult(),
        }
    )
    reranker = _FacetReranker(
        {
            "removed": {"a1": 0.92, "a2": 0.10},
            "deprecated": {"a1": 0.20, "a2": 0.80, "clean1": 0.05},
            "breaking changes": {"a1": 0.30, "a2": 0.15, "clean1": 0.10},
        }
    )
    report = await evaluate_cases(
        _small_golden(), retriever=retriever, reranker=reranker
    )

    assert report.passed is True
    assert report.metrics["pre_gate_recall_at_5"] == 1.0
    assert report.metrics["post_gate_recall_at_5"] == 1.0
    assert report.metrics["abstention_precision"] == 1.0
    assert report.metrics["citation_validity_rate"] == 1.0

    # httpx reranked once per facet; flask too; click had no candidates.
    assert reranker.queries.count("removed") == 2
    assert len(reranker.queries) == 2 * len(DEFAULT_RERANK_QUERIES)
    assert retriever.calls[0]["package"] == "httpx"
    assert retriever.calls[0]["top_k"] == DEFAULT_RERANK_CANDIDATES

    by_id = {case.id: case for case in report.cases}
    httpx_case = by_id["b1"]
    # Top-5 merged by max facet score: a1 (0.92) before a2 (0.80).
    assert httpx_case.pre_gate_chunk_ids == ["a1", "a2"]
    assert httpx_case.pre_gate_scores == {"a1": 0.92, "a2": 0.8}
    # Both pass the 0.35 gate and reach the stubbed LLM as post-gate context.
    assert httpx_case.post_gate_chunk_ids == ["a1", "a2"]
    assert httpx_case.query == build_query("httpx", "0.25.0")
    assert by_id["c1"].actual_status == "ABSTAINED_NO_EVIDENCE"
    assert by_id["u1"].actual_status == "ABSTAINED_NO_EVIDENCE"
    assert by_id["u1"].candidate_chunk_ids == []


async def test_evaluate_cases_detects_failed_gate_and_reports_it():
    a1 = _chunk("a1", "httpx", "0.25.0")
    retriever = _FakeRetriever(
        {
            "httpx": HybridResult(dense=[a1], sparse=[a1]),
            "flask": HybridResult(dense=[_chunk("clean1", "flask", "2.1.0")]),
            "click": HybridResult(),
        }
    )
    reranker = _FacetReranker(
        {
            "removed": {"a1": 0.5, "clean1": 0.9},
        }
    )
    report = await evaluate_cases(
        _small_golden(gates=Gates(abstention_precision=0.90)),
        retriever=retriever,
        reranker=reranker,
    )
    assert report.passed is False
    assert report.gates["abstention_precision"] is False
    assert report.gates["pre_gate_recall_at_5"] is True
    by_id = {case.id: case for case in report.cases}
    assert by_id["c1"].actual_status == "UPGRADE_REQUIRED"
    markdown = format_markdown(report)
    assert "not abstained" in markdown
    assert "FAIL" in markdown


def test_format_markdown_passing_report():
    golden = _small_golden()
    metrics = {
        "pre_gate_recall_at_5": 1.0,
        "post_gate_recall_at_5": 1.0,
        "abstention_precision": 1.0,
        "citation_validity_rate": 1.0,
        "breaking_cases": 1,
        "clean_cases": 2,
        "breaking_pre_gate_perfect": 1,
        "breaking_post_gate_perfect": 1,
        "clean_abstained": 2,
        "citations_returned": 0,
    }
    gates = check_gates(metrics, golden.gates)
    from depguard.evals.run_evals import EvalReport

    report = EvalReport(
        metrics=metrics,
        gates=gates,
        gate_thresholds=golden.gates.model_dump(),
        passed=True,
    )
    markdown = format_markdown(report)
    assert "Overall: PASS" in markdown
    assert "Pre-gate Recall@5" in markdown
    assert "Clean/unanswerable cases: 2 (strictly abstained: 2)" in markdown


async def test_case_osv_and_stub_llm_records_post_gate_context():
    chunk = _chunk("a1", "httpx", "0.25.0")
    case = _small_golden().cases[0]
    osv = CaseOSV(case)
    vulns = await osv.get_vulnerabilities([])
    assert [vuln.fixed_versions for vuln in vulns] == [["0.25.0"]]
    stub = StubLLM()
    synthesis = await stub.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [chunk]
    )
    assert synthesis.citations == []
    assert synthesis.provider == "eval-stub"
    assert stub.calls[0]["chunk_ids"] == ["a1"]

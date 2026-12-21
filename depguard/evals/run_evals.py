"""CI-gated evaluation harness for DepGuard (DESIGN.md section 6).

The harness drives the real ``AnalyzeService`` over the golden set with:

* real Qdrant hybrid retrieval (``QdrantSearchStore`` + ``OnnxEmbedder``),
* real fp32 ``OnnxReranker`` (MiniLM cross-encoder) against the fixture index,
* a deterministic in-memory OSV port that reports the case's target version,
* a no-op LLM stub (the LLM leg is skipped in CI, so no API keys are needed;
  citation validation is covered by the unit tests).

For every case it captures the reranker top-5 before the abstention gate and
the chunks that actually reach the LLM after the gate. It then computes:

* ``pre_gate_recall_at_5``  - mean per-case Recall@5 on 30 breaking cases,
* ``post_gate_recall_at_5`` - same after the 0.35 abstention threshold,
* ``abstention_precision``  - strict fraction of 20 clean/unanswerable cases
  whose status is ``ABSTAINED_NO_EVIDENCE`` or ``UNINDEXED_CHANGELOG``
  (a gate pass, i.e. ``UPGRADE_REQUIRED``, counts as a false positive),
* ``citation_validity_rate`` - 100% if every returned citation references a
  chunk in the post-gate context (vacuously 1.0 with the stub LLM).

Exit code 0 iff every gate passes. Usage from the repo root::

    python -m depguard.evals.run_evals --qdrant-url http://localhost:6333
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from depguard.core.fusion import ABSTENTION_THRESHOLD, rrf_fuse
from depguard.core.models import (
    DependencySpec,
    RerankedChunk,
    RetrievalChunk,
    SynthesisResult,
    Vuln,
)
from depguard.services.analyze import DEFAULT_RERANK_TOP_K, AnalyzeService

DEFAULT_GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"
DEFAULT_FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixture_corpus"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "changelogs"

IssueKind = Literal["breaking", "clean", "unanswerable"]
ExpectedStatus = Literal["UPGRADE_REQUIRED", "ABSTAINED_NO_EVIDENCE", "UNINDEXED_CHANGELOG"]
ABSTAINED_STATUSES = frozenset({"ABSTAINED_NO_EVIDENCE", "UNINDEXED_CHANGELOG"})


# --------------------------------------------------------------------------
# Golden-set schema
# --------------------------------------------------------------------------


class Gates(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pre_gate_recall_at_5: float = Field(0.85, ge=0.0, le=1.0)
    post_gate_recall_at_5: float = Field(0.85, ge=0.0, le=1.0)
    abstention_precision: float = Field(0.90, ge=0.0, le=1.0)
    citation_validity_rate: float = Field(1.0, ge=0.0, le=1.0)


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: IssueKind
    package: str = Field(min_length=1)
    current_version: str = Field(min_length=1)
    target_version: str = Field(min_length=1)
    expected_status: ExpectedStatus
    expected_chunk_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _check_shape(self) -> "GoldenCase":
        if self.kind == "breaking":
            if not self.expected_chunk_ids:
                raise ValueError("breaking cases require at least one expected chunk id")
            if self.expected_status != "UPGRADE_REQUIRED":
                raise ValueError("breaking cases must expect UPGRADE_REQUIRED")
        else:
            if self.expected_chunk_ids:
                raise ValueError("clean/unanswerable cases must not expect chunks")
            if self.expected_status not in ABSTAINED_STATUSES:
                raise ValueError(
                    "clean/unanswerable cases must expect an abstained status"
                )
        return self


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    description: str = ""
    indexed_packages: list[str] = Field(min_length=1)
    gates: Gates = Field(default_factory=Gates)
    cases: list[GoldenCase]

    @model_validator(mode="after")
    def _check_set(self) -> "GoldenSet":
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case ids must be unique")
        keys = [
            (case.package, case.current_version, case.target_version)
            for case in self.cases
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("golden cases must be unique per (package, current, target)")
        known = set(self.indexed_packages)
        for case in self.cases:
            if case.package not in known:
                raise ValueError(
                    f"case {case.id} references package {case.package!r} "
                    "outside indexed_packages"
                )
        return self


def load_golden_set(path: Path | str = DEFAULT_GOLDEN_SET_PATH) -> GoldenSet:
    """Load and validate the golden set JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return GoldenSet.model_validate(raw)


# --------------------------------------------------------------------------
# Ports used by the harness
# --------------------------------------------------------------------------


class CaseOSV:
    """Reports one vulnerability per case with the case target as the fix."""

    def __init__(self, case: GoldenCase) -> None:
        self._case = case
        self.cache_hits = 0
        self.calls: list[list[DependencySpec]] = []

    async def get_vulnerabilities(self, dependencies: list[DependencySpec]) -> list[Vuln]:
        self.calls.append(list(dependencies))
        return [
            Vuln(
                vuln_id=f"EVAL-{self._case.id}",
                package=self._case.package,
                summary=f"synthetic eval vulnerability for {self._case.id}",
                fixed_versions=[self._case.target_version],
            )
        ]


class StubLLM:
    """No-op synthesis: returns no citations and records the post-gate context."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def synthesize_breaking_changes(
        self,
        package: str,
        current_version: str,
        target_version: str,
        chunks: list[RetrievalChunk],
    ) -> SynthesisResult:
        self.calls.append(
            {
                "package": package,
                "current_version": current_version,
                "target_version": target_version,
                "chunk_ids": [chunk.chunk_id for chunk in chunks],
            }
        )
        return SynthesisResult(citations=[], provider="eval-stub")


class _RecordingRetriever:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    async def hybrid_search(
        self,
        package: str,
        current_version: str,
        target_version: str,
        query: str,
        top_k: int = 20,
    ) -> Any:
        result = await self._inner.hybrid_search(
            package, current_version, target_version, query, top_k=top_k
        )
        self.calls.append(
            {
                "package": package,
                "current_version": current_version,
                "target_version": target_version,
                "query": query,
                "top_k": top_k,
                "dense_count": len(result.dense),
                "sparse_count": len(result.sparse),
                "fused_ids": [
                    item.chunk.chunk_id
                    for item in rrf_fuse([result.dense, result.sparse])[:top_k]
                ],
            }
        )
        return result


class _RecordingReranker:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievalChunk],
        top_k: int = 5,
    ) -> list[RerankedChunk]:
        result = await self._inner.rerank(query, chunks, top_k=top_k)
        self.calls.append(
            {
                "query": query,
                "candidate_ids": [chunk.chunk_id for chunk in chunks],
                "top_k": top_k,
                "result": list(result),
            }
        )
        return result


# --------------------------------------------------------------------------
# Metrics and report shapes
# --------------------------------------------------------------------------


def recall_at_k(
    expected_ids: Sequence[str], retrieved_ids: Sequence[str], k: int = 5
) -> float:
    """Fraction of expected chunk IDs present in the top-k retrieved IDs."""
    expected = set(expected_ids)
    if not expected:
        return 1.0
    hits = expected.intersection(retrieved_ids[:k])
    return len(hits) / len(expected)


@dataclass
class CaseResult:
    id: str
    kind: str
    package: str
    current_version: str
    target_version: str
    expected_status: str
    actual_status: str
    expected_chunk_ids: list[str]
    pre_gate_chunk_ids: list[str]
    pre_gate_scores: dict[str, float]
    post_gate_chunk_ids: list[str]
    post_gate_scores: dict[str, float]
    candidate_chunk_ids: list[str]
    query: str
    pre_gate_recall: float | None
    post_gate_recall: float | None
    abstained: bool
    status_ok: bool
    missing_expected_ids: list[str]
    citation_count: int = 0
    invalid_citation_count: int = 0
    dense_count: int = 0
    sparse_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalReport:
    metrics: dict[str, Any]
    gates: dict[str, bool]
    gate_thresholds: dict[str, float]
    passed: bool
    cases: list[CaseResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "gates": self.gates,
            "gate_thresholds": self.gate_thresholds,
            "passed": self.passed,
            "cases": [case.as_dict() for case in self.cases],
        }


def compute_metrics(results: Sequence[CaseResult]) -> dict[str, Any]:
    breaking = [r for r in results if r.kind == "breaking"]
    clean = [r for r in results if r.kind in ("clean", "unanswerable")]
    pre_recalls = [r.pre_gate_recall or 0.0 for r in breaking]
    post_recalls = [r.post_gate_recall or 0.0 for r in breaking]
    abstained = [r for r in clean if r.actual_status in ABSTAINED_STATUSES]
    citations = sum(r.citation_count for r in results)
    invalid = sum(r.invalid_citation_count for r in results)
    citation_validity = (citations - invalid) / citations if citations else 1.0
    return {
        "pre_gate_recall_at_5": (sum(pre_recalls) / len(pre_recalls))
        if pre_recalls
        else 0.0,
        "post_gate_recall_at_5": (sum(post_recalls) / len(post_recalls))
        if post_recalls
        else 0.0,
        "abstention_precision": (len(abstained) / len(clean)) if clean else 1.0,
        "citation_validity_rate": citation_validity,
        "breaking_cases": len(breaking),
        "clean_cases": len(clean),
        "breaking_pre_gate_perfect": sum(1 for r in pre_recalls if r == 1.0),
        "breaking_post_gate_perfect": sum(1 for r in post_recalls if r == 1.0),
        "clean_abstained": len(abstained),
        "citations_returned": citations,
    }


def check_gates(metrics: dict[str, Any], gates: Gates) -> dict[str, bool]:
    return {
        "pre_gate_recall_at_5": metrics["pre_gate_recall_at_5"]
        >= gates.pre_gate_recall_at_5,
        "post_gate_recall_at_5": metrics["post_gate_recall_at_5"]
        >= gates.post_gate_recall_at_5,
        "abstention_precision": metrics["abstention_precision"]
        >= gates.abstention_precision,
        "citation_validity_rate": metrics["citation_validity_rate"]
        >= gates.citation_validity_rate,
    }


async def evaluate_cases(
    golden: GoldenSet,
    *,
    retriever: Any,
    reranker: Any,
    llm_factory: Callable[[], Any] = StubLLM,
    osv_factory: Callable[[GoldenCase], Any] = CaseOSV,
) -> EvalReport:
    """Run every golden case through AnalyzeService and compute gate metrics."""
    indexed_packages = set(golden.indexed_packages)
    results: list[CaseResult] = []

    for case in golden.cases:
        recording_retriever = _RecordingRetriever(retriever)
        recording_reranker = _RecordingReranker(reranker)
        llm = llm_factory()
        osv = osv_factory(case)
        service = AnalyzeService(
            osv,
            recording_retriever,
            recording_reranker,
            llm,
            indexed_packages,
            abstention_threshold=ABSTENTION_THRESHOLD,
            rerank_top_k=DEFAULT_RERANK_TOP_K,
        )
        manifest = f"{case.package}=={case.current_version}\n"
        report = await service.analyze("requirements.txt", manifest, f"golden-{case.id}")
        plan = next(
            (p for p in report.packages if p.package == case.package),
            report.packages[0],
        )

        # The service scores every candidate against each rerank facet query
        # and keeps its maximum score. Merge the recorded per-facet calls the
        # same way to reconstruct the pre-gate top-5 and scores.
        best_by_chunk: dict[str, RerankedChunk] = {}
        candidate_ids: list[str] = []
        for index, call in enumerate(recording_reranker.calls):
            if index == 0:
                candidate_ids = list(call["candidate_ids"])
            for item in call["result"]:
                current = best_by_chunk.get(item.chunk.chunk_id)
                if current is None or item.score > current.score:
                    best_by_chunk[item.chunk.chunk_id] = item
        reranked = sorted(
            best_by_chunk.values(),
            key=lambda item: (-item.score, item.chunk.chunk_id),
        )[:DEFAULT_RERANK_TOP_K]
        pre_ids = [item.chunk.chunk_id for item in reranked]
        pre_scores = {
            item.chunk.chunk_id: round(float(item.score), 6) for item in reranked
        }

        # Post-gate context is exactly what the LLM received; when the gate
        # blocks there is no LLM call and the list stays empty.
        llm_call = llm.calls[-1] if getattr(llm, "calls", None) else None
        post_ids = list(llm_call["chunk_ids"]) if llm_call else []
        post_scores = {cid: pre_scores.get(cid, 0.0) for cid in post_ids}

        retrieval_call = (
            recording_retriever.calls[-1] if recording_retriever.calls else None
        )
        # Every facet shares the single hybrid-retrieval query; record that
        # query rather than one of the focused rerank facet strings.
        query = retrieval_call["query"] if retrieval_call else ""

        if case.kind == "breaking":
            pre_recall = recall_at_k(
                case.expected_chunk_ids, pre_ids, k=DEFAULT_RERANK_TOP_K
            )
            post_recall = recall_at_k(
                case.expected_chunk_ids, post_ids, k=DEFAULT_RERANK_TOP_K
            )
            missing = [
                cid for cid in case.expected_chunk_ids if cid not in post_ids
            ]
        else:
            pre_recall = None
            post_recall = None
            missing = []

        valid_ids = set(post_ids)
        invalid_citations = sum(
            1
            for citation in plan.breaking_changes
            if citation.chunk_id not in valid_ids
        )
        results.append(
            CaseResult(
                id=case.id,
                kind=case.kind,
                package=case.package,
                current_version=case.current_version,
                target_version=case.target_version,
                expected_status=case.expected_status,
                actual_status=plan.status,
                expected_chunk_ids=list(case.expected_chunk_ids),
                pre_gate_chunk_ids=pre_ids,
                pre_gate_scores=pre_scores,
                post_gate_chunk_ids=post_ids,
                post_gate_scores=post_scores,
                candidate_chunk_ids=candidate_ids,
                query=query,
                pre_gate_recall=pre_recall,
                post_gate_recall=post_recall,
                abstained=not post_ids,
                status_ok=plan.status == case.expected_status,
                missing_expected_ids=missing,
                citation_count=len(plan.breaking_changes),
                invalid_citation_count=invalid_citations,
                dense_count=(
                    retrieval_call["dense_count"] if retrieval_call else 0
                ),
                sparse_count=(
                    retrieval_call["sparse_count"] if retrieval_call else 0
                ),
            )
        )

    metrics = compute_metrics(results)
    gate_results = check_gates(metrics, golden.gates)
    return EvalReport(
        metrics=metrics,
        gates=gate_results,
        gate_thresholds=golden.gates.model_dump(),
        passed=all(gate_results.values()),
        cases=results,
    )


# --------------------------------------------------------------------------
# Real adapter stack and fixture-index seeding
# --------------------------------------------------------------------------


def seed_fixture_index(
    *,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    collection: str = DEFAULT_COLLECTION,
    fixture_corpus: Path | str = DEFAULT_FIXTURE_CORPUS,
) -> dict[str, Any]:
    """Index the committed fixture corpus into Qdrant if packages are missing.

    Deterministic point IDs make this idempotent; packages already present
    are skipped so local runs reuse the existing index.
    """
    from qdrant_client import QdrantClient

    from depguard.ingestion.embedder import OnnxEmbedder
    from depguard.ingestion.indexer import (
        ensure_collection,
        existing_packages,
        group_by_package,
        index_corpus,
        load_corpus_records,
    )

    records = load_corpus_records(Path(fixture_corpus))
    if not records:
        raise RuntimeError(f"no fixture corpus records found in {fixture_corpus}")
    packages = sorted(group_by_package(records))
    client = QdrantClient(url=qdrant_url, timeout=60.0, check_compatibility=False)
    try:
        ensure_collection(client, collection)
        existing = existing_packages(client, collection, packages)
        to_index = [package for package in packages if package not in existing]
        if not to_index:
            return {
                "packages": len(packages),
                "seeded_packages": 0,
                "skipped_packages": len(existing),
                "points": 0,
            }
        embedder = OnnxEmbedder()
        filtered = [
            record for record in records if record["package"] in set(to_index)
        ]
        points = index_corpus(
            client,
            filtered,
            embedder.encode,
            collection=collection,
            skip_packages=existing,
        )
        return {
            "packages": len(packages),
            "seeded_packages": len(to_index),
            "skipped_packages": len(existing),
            "points": points,
        }
    finally:
        client.close()


async def run_with_real_stack(
    golden: GoldenSet,
    *,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    collection: str = DEFAULT_COLLECTION,
) -> EvalReport:
    from qdrant_client import AsyncQdrantClient

    from depguard.adapters.onnx_reranker import OnnxReranker
    from depguard.adapters.search_store import QdrantSearchStore
    from depguard.ingestion.embedder import OnnxEmbedder

    embedder = OnnxEmbedder()
    reranker = OnnxReranker()
    client = AsyncQdrantClient(url=qdrant_url, timeout=60.0, check_compatibility=False)
    try:
        retriever = QdrantSearchStore(client, embedder, collection=collection)
        return await evaluate_cases(
            golden,
            retriever=retriever,
            reranker=reranker,
        )
    finally:
        await client.close()


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def format_markdown(report: EvalReport) -> str:
    metrics = report.metrics
    thresholds = report.gate_thresholds
    lines = [
        "# DepGuard Evaluation Report",
        "",
        "| Metric | Value | Gate | Status |",
        "| --- | --- | --- | --- |",
        f"| Pre-gate Recall@5 | {metrics['pre_gate_recall_at_5']:.4f} | "
        f">= {thresholds['pre_gate_recall_at_5']:.2f} | "
        f"{'PASS' if report.gates['pre_gate_recall_at_5'] else 'FAIL'} |",
        f"| Post-gate Recall@5 | {metrics['post_gate_recall_at_5']:.4f} | "
        f">= {thresholds['post_gate_recall_at_5']:.2f} | "
        f"{'PASS' if report.gates['post_gate_recall_at_5'] else 'FAIL'} |",
        f"| Abstention Precision | {metrics['abstention_precision']:.4f} | "
        f">= {thresholds['abstention_precision']:.2f} | "
        f"{'PASS' if report.gates['abstention_precision'] else 'FAIL'} |",
        f"| Citation Validity | {metrics['citation_validity_rate']:.4f} | "
        f">= {thresholds['citation_validity_rate']:.2f} | "
        f"{'PASS' if report.gates['citation_validity_rate'] else 'FAIL'} |",
        "",
        f"- Breaking cases: {metrics['breaking_cases']} "
        f"(pre-gate perfect: {metrics['breaking_pre_gate_perfect']}, "
        f"post-gate perfect: {metrics['breaking_post_gate_perfect']})",
        f"- Clean/unanswerable cases: {metrics['clean_cases']} "
        f"(strictly abstained: {metrics['clean_abstained']})",
        f"- Citations returned: {metrics['citations_returned']} (LLM stage stubbed)",
        f"- Overall: {'PASS' if report.passed else 'FAIL'}",
    ]

    failing_breaking = [
        c
        for c in report.cases
        if c.kind == "breaking"
        and (c.post_gate_recall is None or c.post_gate_recall < 1.0)
    ]
    if failing_breaking:
        lines += [
            "",
            "## Breaking cases with incomplete post-gate evidence",
            "",
            "| Case | Package | Window | Status | Pre R@5 | Post R@5 | Missing expected chunks |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for case in failing_breaking:
            lines.append(
                f"| {case.id} | {case.package} | {case.current_version} -> "
                f"{case.target_version} | {case.actual_status} | "
                f"{case.pre_gate_recall:.2f} | {case.post_gate_recall:.2f} | "
                f"{', '.join(case.missing_expected_ids) or '-'} |"
            )

    false_positives = [
        c
        for c in report.cases
        if c.kind in ("clean", "unanswerable")
        and c.actual_status not in ABSTAINED_STATUSES
    ]
    if false_positives:
        lines += [
            "",
            "## Clean/unanswerable cases that were not abstained",
            "",
            "| Case | Package | Window | Status | Top pre-gate score |",
            "| --- | --- | --- | --- | --- |",
        ]
        for case in false_positives:
            top = max(case.pre_gate_scores.values(), default=0.0)
            lines.append(
                f"| {case.id} | {case.package} | {case.current_version} -> "
                f"{case.target_version} | {case.actual_status} | {top:.3f} |"
            )

    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DepGuard's golden-set evaluation gates"
    )
    parser.add_argument(
        "--golden-set", default=str(DEFAULT_GOLDEN_SET_PATH), help="golden set JSON"
    )
    parser.add_argument(
        "--fixture-corpus",
        default=str(DEFAULT_FIXTURE_CORPUS),
        help="committed fixture corpus directory used to seed Qdrant",
    )
    parser.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="assume the collection is already populated from the fixture corpus",
    )
    parser.add_argument(
        "--json-out", default="", help="optional path to write full JSON results"
    )
    parser.add_argument(
        "--md-out", default="", help="optional path to write the markdown summary"
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    golden = load_golden_set(args.golden_set)
    if not args.no_seed:
        seed_info = seed_fixture_index(
            qdrant_url=args.qdrant_url,
            collection=args.collection,
            fixture_corpus=args.fixture_corpus,
        )
        print(
            "fixture index: "
            f"{seed_info['seeded_packages']} seeded, "
            f"{seed_info['skipped_packages']} skipped "
            f"({seed_info['points']} points written)",
            flush=True,
        )
    report = await run_with_real_stack(
        golden, qdrant_url=args.qdrant_url, collection=args.collection
    )
    markdown = format_markdown(report)
    print(markdown, flush=True)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.md_out:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown + "\n", encoding="utf-8")

    return 0 if report.passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # infrastructure / config errors
        print(f"eval harness error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "CaseResult",
    "EvalReport",
    "Gates",
    "GoldenCase",
    "GoldenSet",
    "check_gates",
    "compute_metrics",
    "evaluate_cases",
    "format_markdown",
    "load_golden_set",
    "main",
    "recall_at_k",
    "run_with_real_stack",
    "seed_fixture_index",
]


if __name__ == "__main__":
    sys.exit(main())

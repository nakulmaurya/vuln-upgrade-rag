"""Deterministic builder and validator for ``golden_set.json``.

Every expected chunk ID is recomputed from the committed fixture corpus
(``depguard/evals/fixture_corpus/``) with ``chunker.chunk_release`` so a
chunking change cannot silently leave stale expectations behind.

Usage (repo root):
    python -m depguard.evals.build_golden_set            # write golden_set.json
    python -m depguard.evals.build_golden_set --validate  # verify checked-in file
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

from depguard.core.semver_ops import parse_version, to_version_int
from depguard.evals.run_evals import DEFAULT_FIXTURE_CORPUS, DEFAULT_GOLDEN_SET_PATH, GoldenSet
from depguard.ingestion.chunker import chunk_release, classify_heading

FixtureSelector = Literal["flagged"]

# 30 real breaking/deprecation upgrades, all from the 19 indexed packages.
# "flagged" selects every heading classified as breaking/deprecation in the
# target release; explicit chunk IDs are used where the upstream Markdown uses
# setext headings or bold bullets instead of ATX headings (aiohttp, anyio).
BREAKING_TARGETS: list[tuple[str, str, str]] = [
    ("accelerate", "0.18.0", "flagged"),
    ("accelerate", "0.20.0", "flagged"),
    ("accelerate", "1.7.0", "flagged"),
    ("accelerate", "1.8.0", "flagged"),
    ("accelerate", "1.9.0", "flagged"),
    ("airflow", "1.20.0", "flagged"),
    ("airflow", "2.7.0", "flagged"),
    ("airflow", "2.9.0", "flagged"),
    ("airflow", "2.11.0", "flagged"),
    ("airflow", "3.1.3", "flagged"),
    ("airflow", "3.2.0", "flagged"),
    ("argon2-cffi", "21.2.0", "flagged"),
    ("argon2-cffi", "23.1.0", "flagged"),
    ("ariadne", "1.0.0", "flagged"),
    ("attrs", "21.3.0", "flagged"),
    ("attrs", "22.1.0", "flagged"),
    ("attrs", "22.2.0", "flagged"),
    ("attrs", "23.1.0", "flagged"),
    ("attrs", "24.1.0", "flagged"),
    ("attrs", "24.2.0", "flagged"),
    ("attrs", "24.3.0", "flagged"),
    ("attrs", "25.4.0", "flagged"),
    ("attrs", "26.1.0", "flagged"),
    ("authlib", "1.1.0", "flagged"),
    ("authlib", "1.3.0", "flagged"),
    ("authlib", "1.4.0", "flagged"),
    ("aiohttp", "3.10.0", "chunk_id:a0ff455671796cb5"),
    ("aiohttp", "3.11.0", "chunk_id:59e5bfd386b3eec2"),
    ("aiohttp", "3.14.0", "chunk_id:a08fad472ff84258"),
    ("anyio", "4.0.0", "chunk_id:282912b4f589b8b7"),
]

# 16 clean releases (no breaking/deprecation language anywhere in the release).
CLEAN_TARGETS: list[tuple[str, str]] = [
    ("confluent-kafka", "2.13.2"),
    ("aiohttp", "3.13.5"),
    ("ansible", "2.22.1"),
    ("anyio", "4.15.1"),
    ("apscheduler", "3.11.1"),
    ("argon2-cffi", "21.3.0"),
    ("ariadne", "0.28.0"),
    ("asyncpg", "0.23.0"),
    ("attrs", "23.2.0"),
    ("authlib", "1.9.9"),
    ("bandit", "1.9.1"),
    ("black", "26.3.1"),
    ("build", "1.6.1"),
    ("cattrs", "25.1.1"),
    ("celery", "5.6.2"),
    ("click", "8.1.7"),
]

# 4 unanswerable upgrades: target version has no indexed release chunks, so the
# version window is empty and the pipeline must abstain without an LLM call.
UNANSWERABLE_TARGETS: list[tuple[str, str]] = [
    ("aiohttp", "3.14.6"),
    ("anyio", "4.16.1"),
    ("black", "26.12.1"),
    ("coverage", "7.18.1"),
]

DESCRIPTION = (
    "50-case golden set scoped to the 19 indexed packages: 30 breaking-change "
    "upgrades (30 packages releases verified from the committed fixture corpus) "
    "and 20 clean/unanswerable upgrades testing strict abstention."
)


def load_fixture_records(corpus_dir: Path) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(corpus_dir.glob("*.jsonl")):
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records[path.stem] = rows
    return records


def _final_releases(records: list[dict[str, Any]]) -> list[tuple[int, str]]:
    finals: list[tuple[int, str]] = []
    for record in records:
        try:
            version = parse_version(record["version"])
        except Exception:
            continue
        if version.is_prerelease:
            continue
        finals.append((to_version_int(record["version"]), record["version"]))
    finals.sort(key=lambda item: (item[0], item[1]))
    return finals


def _release_chunks(
    package: str, records: list[dict[str, Any]], version: str
) -> list[dict[str, Any]]:
    for record in records:
        if record["version"] != version:
            continue
        return chunk_release(
            package,
            version,
            record.get("body") or "",
            record.get("url", ""),
            record.get("published_at", ""),
        )
    raise ValueError(f"{package}@{version} not found in fixture corpus")


def _current_version(package: str, records: list[dict[str, Any]], target: str) -> str:
    finals = [version for _, version in _final_releases(records)]
    if target not in finals:
        raise ValueError(f"target release {package}@{target} is not a final fixture release")
    index = finals.index(target)
    if index == 0:
        return "0.0.0"
    return finals[index - 1]


def build_golden_set(corpus_dir: Path = DEFAULT_FIXTURE_CORPUS) -> dict[str, Any]:
    records = load_fixture_records(corpus_dir)
    indexed_packages = sorted(records)

    cases: list[dict[str, Any]] = []
    for package, target, selector in BREAKING_TARGETS:
        chunks = _release_chunks(package, records[package], target)
        if selector == "flagged":
            expected = [
                chunk["chunk_id"]
                for chunk in chunks
                if classify_heading(chunk["heading"]) in ("breaking", "deprecation")
            ]
            if not expected:
                raise ValueError(
                    f"{package}@{target} has no breaking/deprecation heading chunks"
                )
        else:
            chunk_id = selector.split(":", 1)[1]
            matching = [chunk["chunk_id"] for chunk in chunks if chunk["chunk_id"] == chunk_id]
            if not matching:
                raise ValueError(f"{package}@{target} missing chunk {chunk_id}")
            expected = matching
        cases.append(
            {
                "id": f"breaking-{package}-{target}",
                "kind": "breaking",
                "package": package,
                "current_version": _current_version(package, records[package], target),
                "target_version": target,
                "expected_status": "UPGRADE_REQUIRED",
                "expected_chunk_ids": expected,
                "notes": (
                    f"{package} {target} release: {len(expected)} breaking/deprecation "
                    "chunk(s) selected from the fixture corpus."
                ),
            }
        )

    for package, target in CLEAN_TARGETS:
        chunks = _release_chunks(package, records[package], target)
        if not chunks:
            raise ValueError(f"clean target {package}@{target} has no chunks")
        for chunk in chunks:
            if classify_heading(chunk["heading"]) in ("breaking", "deprecation"):
                raise ValueError(
                    f"clean target {package}@{target} has flagged heading {chunk['heading']!r}"
                )
        cases.append(
            {
                "id": f"clean-{package}-{target}",
                "kind": "clean",
                "package": package,
                "current_version": _current_version(package, records[package], target),
                "target_version": target,
                "expected_status": "ABSTAINED_NO_EVIDENCE",
                "expected_chunk_ids": [],
                "notes": (
                    f"{package} {target} is a clean release with {len(chunks)} "
                    "non-breaking chunk(s); the gate must abstain."
                ),
            }
        )

    for package, target in UNANSWERABLE_TARGETS:
        finals = _final_releases(records[package])
        current = finals[-1][1]
        if parse_version(target) <= parse_version(current):
            raise ValueError(f"unanswerable target {package}@{target} must exceed {current}")
        cases.append(
            {
                "id": f"unanswerable-{package}-{target}",
                "kind": "unanswerable",
                "package": package,
                "current_version": current,
                "target_version": target,
                "expected_status": "ABSTAINED_NO_EVIDENCE",
                "expected_chunk_ids": [],
                "notes": (
                    f"{package} has no indexed release in ({current}, {target}]; "
                    "empty evidence window must abstain."
                ),
            }
        )

    payload = {
        "version": 1,
        "description": DESCRIPTION,
        "indexed_packages": indexed_packages,
        "gates": {
            "pre_gate_recall_at_5": 0.85,
            "post_gate_recall_at_5": 0.85,
            "abstention_precision": 0.90,
            "citation_validity_rate": 1.0,
        },
        "cases": cases,
    }
    golden = GoldenSet.model_validate(payload)
    errors = validate_counts(golden)
    if errors:
        raise ValueError("; ".join(errors))
    return golden.model_dump()


def validate_counts(golden: GoldenSet) -> list[str]:
    errors: list[str] = []
    if len(golden.cases) != 50:
        errors.append(f"expected 50 cases, found {len(golden.cases)}")
    breaking = sum(1 for case in golden.cases if case.kind == "breaking")
    clean = sum(1 for case in golden.cases if case.kind in ("clean", "unanswerable"))
    if breaking != 30:
        errors.append(f"expected 30 breaking cases, found {breaking}")
    if clean != 20:
        errors.append(f"expected 20 clean/unanswerable cases, found {clean}")
    return errors


def validate_against_fixture(
    golden_path: Path, corpus_dir: Path
) -> list[str]:
    """Recompute expectations from the fixture corpus and compare on-disk JSON."""
    if not golden_path.exists():
        return [f"golden set not found: {golden_path}"]
    on_disk = GoldenSet.model_validate(json.loads(golden_path.read_text(encoding="utf-8")))
    errors = validate_counts(on_disk)
    rebuilt = GoldenSet.model_validate(build_golden_set(corpus_dir))
    if on_disk.model_dump() != rebuilt.model_dump():
        errors.append(
            f"{golden_path} is stale: rebuild with python -m depguard.evals.build_golden_set"
        )
    return errors


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or validate golden_set.json")
    parser.add_argument("--fixture-corpus", default=str(DEFAULT_FIXTURE_CORPUS))
    parser.add_argument("--output", default=str(DEFAULT_GOLDEN_SET_PATH))
    parser.add_argument(
        "--validate",
        action="store_true",
        help="verify the checked-in golden set matches a fresh fixture recompute",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    corpus_dir = Path(args.fixture_corpus)
    output = Path(args.output)
    if args.validate:
        errors = validate_against_fixture(output, corpus_dir)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"ok: {output} matches the fixture corpus")
        return 0
    payload = build_golden_set(corpus_dir)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {output} ({len(payload['cases'])} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

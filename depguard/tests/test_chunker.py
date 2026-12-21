"""Unit tests for ingestion/chunker.py — pure logic, no services."""

import hashlib

from depguard.ingestion.chunker import (
    MAX_WORDS,
    chunk_release,
    classify_heading,
    estimate_tokens,
)

BODY = """## Breaking Changes

Removed `Model.parse_obj` — use `model_validate` instead.

## Deprecations

The `Config` class is deprecated.

## What's Changed

Validation now happens eagerly by default.

## Added

New `model_construct` fast path.
"""


def chunk_id_for(package, version, heading, idx):
    return hashlib.sha256(f"{package}:{version}:{heading}:{idx}".encode()).hexdigest()[:16]


class TestClassifyHeading:
    def test_breaking(self):
        assert classify_heading("Breaking Changes") == "breaking"
        assert classify_heading("Removed features") == "breaking"
        assert classify_heading("Backwards Incompatible Updates") == "breaking"

    def test_deprecation(self):
        assert classify_heading("Deprecated Features") == "deprecation"
        assert classify_heading("Deprecations and Removals") == "breaking"  # breaking wins

    def test_behavior_change(self):
        assert classify_heading("What's Changed") == "behavior_change"
        assert classify_heading("Behavior Changes") == "behavior_change"

    def test_other(self):
        assert classify_heading("Added") == "other"
        assert classify_heading("Fixed") == "other"
        assert classify_heading("Security") == "other"


class TestChunkRelease:
    def test_sections_split_by_heading(self):
        chunks = chunk_release("pydantic", "2.0.0", BODY, source_url="https://example.com")
        assert len(chunks) == 4
        headings = [c["heading"] for c in chunks]
        assert headings == ["Breaking Changes", "Deprecations", "What's Changed", "Added"]
        assert [c["classification"] for c in chunks] == [
            "breaking",
            "deprecation",
            "behavior_change",
            "other",
        ]

    def test_chunk_fields_and_version_int(self):
        chunks = chunk_release("pydantic", "2.10.0", BODY)
        first = chunks[0]
        assert first["package"] == "pydantic"
        assert first["release_version"] == "2.10.0"
        assert first["version_int"] == 2 * 1_000_000 + 10 * 1_000
        assert first["source_url"] == ""
        assert "Removed `Model.parse_obj`" in first["text"]
        assert first["text"].startswith("Breaking Changes\n\n")  # heading embedded for context

    def test_chunk_id_matches_design_formula(self):
        chunks = chunk_release("pydantic", "2.0.0", BODY)
        assert chunks[0]["chunk_id"] == chunk_id_for("pydantic", "2.0.0", "Breaking Changes", 0)
        assert chunks[3]["chunk_id"] == chunk_id_for("pydantic", "2.0.0", "Added", 3)

    def test_chunk_ids_are_deterministic(self):
        first = chunk_release("requests", "2.31.0", BODY)
        second = chunk_release("requests", "2.31.0", BODY)
        assert [c["chunk_id"] for c in first] == [c["chunk_id"] for c in second]
        assert len({c["chunk_id"] for c in first}) == len(first)  # unique within release

    def test_no_headings_single_chunk(self):
        chunks = chunk_release("flask", "3.0.0", "Minor bugfixes and performance work.")
        assert len(chunks) == 1
        assert chunks[0]["heading"] == ""
        assert chunks[0]["classification"] == "other"

    def test_bold_line_treated_as_heading(self):
        body = "**Breaking Changes**\n\nSwitched defaults entirely.\n"
        chunks = chunk_release("flask", "3.0.0", body)
        assert chunks[0]["heading"] == "Breaking Changes"
        assert chunks[0]["classification"] == "breaking"

    def test_empty_body_yields_no_chunks(self):
        assert chunk_release("x", "1.0.0", "") == []
        assert chunk_release("x", "1.0.0", "   \n  ") == []

    def test_invalid_version_yields_no_chunks(self):
        assert chunk_release("x", "not-a-version", BODY) == []

    def test_oversized_section_is_split(self):
        long_section = "## What's Changed\n\n" + "\n\n".join(
            f"Paragraph {i} " + "word " * 40 for i in range(20)
        )
        chunks = chunk_release("fastapi", "0.100.0", long_section)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk["text"].split()) <= MAX_WORDS + 10  # heading allowance

    def test_giant_single_paragraph_hard_wraps(self):
        giant = "## Notes\n\n" + "word " * (MAX_WORDS * 3)
        chunks = chunk_release("fastapi", "0.100.0", giant)
        assert len(chunks) >= 3

    def test_intro_section_before_first_heading_is_kept(self):
        body = "This release is huge.\n\n## Added\n\nNew thing.\n"
        chunks = chunk_release("x", "1.0.0", body)
        assert len(chunks) == 2
        assert chunks[0]["heading"] == ""
        assert "This release is huge." in chunks[0]["text"]


def test_estimate_tokens_is_sane():
    text = "one two three four"
    assert estimate_tokens(text) == int(4 * 1.3)

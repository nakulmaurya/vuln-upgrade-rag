"""Markdown changelog chunking: heading split, 400-token cap, deterministic IDs.

Pure text-in / data-out — no I/O and no model files. Token counts are
estimated (words x 1.3, the bge wordpiece ratio) so this module stays
unit-testable without ONNX.

chunk_id = sha256(f"{pkg}:{ver}:{heading}:{idx}")[:16]   (DESIGN.md section 5)
The ID is deterministic, so re-indexing overwrites points instead of
duplicating them.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from depguard.core.semver_ops import VersionParseError, to_version_int

MAX_TOKENS = 400  # DESIGN.md chunk cap
_WORDS_PER_TOKEN = 1.3
MAX_WORDS = int(MAX_TOKENS / _WORDS_PER_TOKEN)  # ~307 words

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_BOLD_HEADING_RE = re.compile(r"^\*\*(.+?)\*\*:?\s*$")
_BREAKING_RE = re.compile(r"breaking|incompatible|remov", re.IGNORECASE)
_DEPRECATION_RE = re.compile(r"deprecat", re.IGNORECASE)
_BEHAVIOR_RE = re.compile(r"chang|behaviou?r", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate (words x 1.3)."""
    return int(len(text.split()) * _WORDS_PER_TOKEN)


def classify_heading(heading: str) -> str:
    """Map a heading to a severity hint.

    Matches core.models.Severity plus "other"; "other" sections are still
    indexed (release context helps retrieval) but the query pipeline can
    deprioritize them.
    """
    if _BREAKING_RE.search(heading):
        return "breaking"
    if _DEPRECATION_RE.search(heading):
        return "deprecation"
    if _BEHAVIOR_RE.search(heading):
        return "behavior_change"
    return "other"


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into (heading, text) sections.

    Sections start at ##/###... headings; bold-only lines are treated as
    pseudo-headings (common in GitHub release notes). Text before the first
    heading becomes the "" (intro) section.
    """
    sections: list[list[Any]] = [["", []]]
    for line in body.splitlines():
        match = _HEADING_RE.match(line) or _BOLD_HEADING_RE.match(line)
        if match:
            sections.append([match.group(1).strip(), []])
        else:
            sections[-1][1].append(line)
    result: list[tuple[str, str]] = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if text:
            result.append((heading, text))
    return result


def _split_oversized(text: str, max_words: int) -> list[str]:
    """Split an oversized section on paragraph boundaries.

    A single giant paragraph is hard-wrapped by words as a last resort.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts: list[str] = []
    current: list[str] = []
    current_words = 0

    for paragraph in paragraphs:
        words = len(paragraph.split())
        if words > max_words:
            if current:
                parts.append("\n\n".join(current))
                current, current_words = [], 0
            word_list = paragraph.split()
            for i in range(0, len(word_list), max_words):
                parts.append(" ".join(word_list[i : i + max_words]))
            continue
        if current and current_words + words > max_words:
            parts.append("\n\n".join(current))
            current, current_words = [], 0
        current.append(paragraph)
        current_words += words

    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_release(
    package: str,
    version: str,
    body: str,
    source_url: str = "",
    published_at: str = "",
) -> list[dict[str, Any]]:
    """Chunk one release body into RetrievalChunk-shaped dicts.

    Returns [] for empty bodies and unparseable versions (the fetch report
    already tracks those upstream). Each chunk's embedded text includes its
    heading so the vector carries the section's semantic context.
    """
    try:
        version_int = to_version_int(version)
    except VersionParseError:
        return []
    if not body or not body.strip():
        return []

    chunks: list[dict[str, Any]] = []
    idx = 0
    for heading, text in _split_sections(body):
        pieces = _split_oversized(text, MAX_WORDS) if len(text.split()) > MAX_WORDS else [text]
        for piece in pieces:
            chunk_id = hashlib.sha256(
                f"{package}:{version}:{heading}:{idx}".encode("utf-8")
            ).hexdigest()[:16]
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "package": package,
                    "release_version": version,
                    "version_int": version_int,
                    "heading": heading,
                    "classification": classify_heading(heading),
                    "text": f"{heading}\n\n{piece}" if heading else piece,
                    "source_url": source_url,
                    "published_at": published_at,
                }
            )
            idx += 1
    return chunks

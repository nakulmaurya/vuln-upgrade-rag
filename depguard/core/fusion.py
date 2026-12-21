"""Rank fusion, abstention gating, and citation validation (pure functions).

Pipeline position (DESIGN.md section 2):
- ``rrf_fuse`` merges BM25 and dense retrieval rankings via Reciprocal Rank
  Fusion before reranking.
- ``apply_abstention`` keeps only reranker-passing chunks; an empty result
  triggers the deterministic ``ABSTAINED_NO_EVIDENCE`` status (no LLM call).
- ``validate_citations`` strips or flags any hallucinated chunk_id returned
  by the LLM synthesis stage.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from depguard.core.models import BreakingChangeCitation, FusedChunk, RerankedChunk, RetrievalChunk

RRF_K = 60
ABSTENTION_THRESHOLD = 0.35
DEFAULT_TOP_K = 5


def rrf_fuse(rankings: Sequence[Sequence[RetrievalChunk]], k: int = RRF_K) -> list[FusedChunk]:
    """Merge multiple chunk rankings via Reciprocal Rank Fusion.

    score(chunk) = sum over rankings of 1 / (k + rank). Chunks appearing in
    more rankings rank higher; ties break deterministically by chunk_id.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, RetrievalChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)

    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [FusedChunk(chunk=first_seen[cid], rrf_score=scores[cid]) for cid in ordered]


def apply_abstention(
    reranked: Sequence[RerankedChunk],
    threshold: float = ABSTENTION_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> list[RerankedChunk]:
    """Keep at most top_k chunks scoring >= threshold, best first.

    An empty return value means the pipeline must abstain: emit
    ABSTAINED_NO_EVIDENCE and skip the LLM entirely.
    """
    passing = [r for r in reranked if r.score >= threshold]
    passing.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
    return passing[:top_k]


class CitationValidation(NamedTuple):
    """Outcome of post-generation citation checking."""

    valid: list[BreakingChangeCitation]
    rejected: list[BreakingChangeCitation]


def validate_citations(
    citations: Sequence[BreakingChangeCitation],
    valid_chunk_ids: Sequence[str],
) -> CitationValidation:
    """Split LLM citations into valid ones and hallucinated ones.

    Every citation whose chunk_id is not present in the retrieved context is
    rejected so the API layer can strip or flag it (Citation Validity Rate
    must be 100% per the eval gates).
    """
    allowed = set(valid_chunk_ids)
    valid: list[BreakingChangeCitation] = []
    rejected: list[BreakingChangeCitation] = []
    for citation in citations:
        if citation.chunk_id in allowed:
            valid.append(citation)
        else:
            rejected.append(citation)
    return CitationValidation(valid=valid, rejected=rejected)

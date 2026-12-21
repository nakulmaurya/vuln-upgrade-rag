"""LLMPort implementation used when no LLM provider is configured.

``AnalyzeService`` already treats ``LLMUnavailableError`` as "abstain for this
package instead of failing the request" (DESIGN.md: explicit abstention when
evidence cannot be synthesized). Returning this adapter instead of an
``LLMRouter`` lets the API boot without any API keys and still deliver
deterministic CVE/target results.
"""

from __future__ import annotations

from depguard.core.models import RetrievalChunk, SynthesisResult
from depguard.core.ports import LLMUnavailableError, LLMPort


class UnavailableLLM(LLMPort):
    """Always abstains: synthesis is not configured."""

    async def synthesize_breaking_changes(
        self,
        package: str,
        current_version: str,
        target_version: str,
        chunks: list[RetrievalChunk],
    ) -> SynthesisResult:
        raise LLMUnavailableError("no LLM provider configured")

    async def aclose(self) -> None:
        """Nothing to release (kept for lifecycle uniformity with LLMRouter)."""
        return None


__all__ = ["UnavailableLLM"]

"""Live smoke tests against real LLM providers (marker: live).

Excluded from the default run (pytest.ini: -m "not live"). Run explicitly:

    $env:GROQ_API_KEY = "..."
    $env:OPENROUTER_API_KEY = "..."
    python -m pytest -m live -q

Each test skips when its required key is missing.
"""

import os

import pytest

from depguard.adapters.llm_router import (
    LLMRouter,
    groq_provider,
    openrouter_provider,
)
from depguard.core.fusion import validate_citations
from depguard.core.models import RetrievalChunk

pytestmark = pytest.mark.live

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")

CHUNKS = [
    RetrievalChunk(
        chunk_id="a1b2c3d4e5f60718",
        package="httpx",
        release_version="0.25.0",
        version_int=25_000,
        heading="Deprecations",
        text=(
            "Deprecations\n\nThe `app=...` argument is deprecated, use "
            "`transport=ASGITransport(...)` instead."
        ),
        source_url="https://github.com/encode/httpx/releases/tag/0.25.0",
    ),
    RetrievalChunk(
        chunk_id="b2c3d4e5f6071829",
        package="httpx",
        release_version="0.25.0",
        version_int=25_000,
        heading="Added",
        text="Added\n\nSupport for HTTP/2 push.",
        source_url="https://github.com/encode/httpx/releases/tag/0.25.0",
    ),
]

VALID_IDS = [chunk.chunk_id for chunk in CHUNKS]


@pytest.mark.skipif(not GROQ_KEY, reason="GROQ_API_KEY not set")
async def test_groq_synthesizes_valid_cited_breaking_changes():
    router = LLMRouter(groq_provider(GROQ_KEY))
    try:
        result = await router.synthesize_breaking_changes(
            "httpx", "0.24.0", "0.25.0", CHUNKS
        )
    finally:
        await router.aclose()

    assert result.provider == "groq"
    assert result.citations, "expected at least one breaking/deprecation citation"
    validation = validate_citations(result.citations, VALID_IDS)
    assert validation.rejected == [], f"hallucinated ids: {validation.rejected}"
    assert validation.valid[0].chunk_id == CHUNKS[0].chunk_id
    assert validation.valid[0].release_version == "0.25.0"
    assert result.prompt_tokens > 0 and result.completion_tokens > 0
    assert result.cost_usd > 0


@pytest.mark.skipif(
    not (GROQ_KEY and OPENROUTER_KEY), reason="GROQ_API_KEY/OPENROUTER_API_KEY not set"
)
async def test_openrouter_fallback_serves_when_primary_key_is_invalid():
    router = LLMRouter(
        groq_provider("invalid-key-for-fallback-test"),
        openrouter_provider(OPENROUTER_KEY),
        max_attempts=1,
    )
    try:
        result = await router.synthesize_breaking_changes(
            "httpx", "0.24.0", "0.25.0", CHUNKS
        )
    finally:
        await router.aclose()

    assert result.provider == "openrouter"
    assert result.citations, "fallback should still cite the deprecation chunk"
    validation = validate_citations(result.citations, VALID_IDS)
    assert validation.rejected == []
    assert result.cost_usd == 0.0


@pytest.mark.skipif(not OPENROUTER_KEY, reason="OPENROUTER_API_KEY not set")
async def test_openrouter_standalone_parses_json():
    router = LLMRouter(openrouter_provider(OPENROUTER_KEY))
    try:
        result = await router.synthesize_breaking_changes(
            "httpx", "0.24.0", "0.25.0", CHUNKS
        )
    finally:
        await router.aclose()

    assert result.provider == "openrouter"
    validation = validate_citations(result.citations, VALID_IDS)
    assert validation.rejected == []

"""Tests for adapters/llm_router.py via httpx.MockTransport (no network)."""

import json

import httpx
import pytest

from depguard.adapters.llm_router import (
    CircuitBreaker,
    LLMRouter,
    LLMResponseError,
    _extract_json_object,
    groq_provider,
    openrouter_provider,
)
from depguard.core.models import RetrievalChunk
from depguard.core.ports import LLMUnavailableError


async def noop_sleep(_seconds: float) -> None:
    return None


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_chunk(chunk_id: str = "c1") -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        package="httpx",
        release_version="0.25.0",
        version_int=25_000,
        heading="Deprecations",
        text="Deprecations\n\nThe `app` argument is deprecated; use `transport=`.",
        source_url="https://github.com/encode/httpx/releases/tag/0.25.0",
    )


def chat_response(
    content: str, prompt_tokens: int = 100, completion_tokens: int = 20
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": content, "reasoning": "model thinking"}}
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        },
    )


def citation_json(chunk_id: str = "c1", severity: str = "deprecation") -> str:
    return json.dumps(
        {
            "breaking_changes": [
                {
                    "summary": "The app argument is removed; use transport instead.",
                    "chunk_id": chunk_id,
                    "severity": severity,
                }
            ]
        }
    )


class Recorder:
    """Routes requests by host and records every call."""

    def __init__(self, primary=None, fallback=None):
        self.primary_calls: list[httpx.Request] = []
        self.fallback_calls: list[httpx.Request] = []
        self._primary = primary
        self._fallback = fallback

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            self.primary_calls.append(request)
            if callable(self._primary):
                return self._primary(request)
            return self._primary or chat_response(citation_json())
        self.fallback_calls.append(request)
        if callable(self._fallback):
            return self._fallback(request)
        return self._fallback or chat_response(citation_json())


def make_router(
    recorder: Recorder,
    *,
    fallback: bool = True,
    breaker: CircuitBreaker | None = None,
    max_attempts: int = 2,
) -> LLMRouter:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    return LLMRouter(
        groq_provider("test-groq-key"),
        openrouter_provider("test-or-key") if fallback else None,
        client=client,
        max_attempts=max_attempts,
        sleep=noop_sleep,
        breaker=breaker,
    )


async def test_primary_success_maps_citations_and_cost():
    recorder = Recorder(primary=chat_response(citation_json()))
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk("c1")]
    )

    assert result.provider == "groq"
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.chunk_id == "c1"
    # Attribution is resolved from the retrieved chunk, not from the model.
    assert citation.release_version == "0.25.0"
    assert citation.source_url.endswith("0.25.0")
    assert citation.severity == "deprecation"
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 20
    assert result.cost_usd == pytest.approx((100 * 0.33 + 20 * 0.71) / 1_000_000)
    assert recorder.fallback_calls == []


async def test_primary_request_is_strict_schema_with_groq_options():
    recorder = Recorder()
    router = make_router(recorder)

    await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk("c1")]
    )

    (request,) = recorder.primary_calls
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-groq-key"
    body = json.loads(request.content)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"
    assert body["include_reasoning"] is False
    assert body["max_completion_tokens"] == 1500
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    # GPT-OSS on Groq: instructions live in the user message, no system prompt.
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert "c1" in body["messages"][0]["content"]
    assert "0.24.0" in body["messages"][0]["content"]


async def test_retry_on_503_then_success():
    class Flaky:
        def __init__(self):
            self.calls = 0

        def __call__(self, request):
            self.calls += 1
            if self.calls == 1:
                return httpx.Response(503)
            return chat_response(citation_json())

    flaky = Flaky()
    recorder = Recorder(primary=flaky)
    router = make_router(recorder, max_attempts=3)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert result.provider == "groq"
    assert len(recorder.primary_calls) == 2


async def test_non_retryable_400_falls_back_without_retrying():
    recorder = Recorder(
        primary=lambda request: httpx.Response(400, json={"error": "bad schema"}),
        fallback=chat_response(citation_json()),
    )
    router = make_router(recorder, max_attempts=3)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert len(recorder.primary_calls) == 1  # 400 is never retried
    assert result.provider == "openrouter"


async def test_fallback_uses_json_object_mode_and_parses_fenced_json():
    fenced = "```json\n" + citation_json() + "\n```"
    recorder = Recorder(
        primary=lambda request: httpx.Response(500),
        fallback=chat_response(fenced, prompt_tokens=70, completion_tokens=30),
    )
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk("c1")]
    )

    assert result.provider == "openrouter"
    assert result.citations[0].chunk_id == "c1"
    assert result.cost_usd == 0.0  # free model
    (fallback_request,) = recorder.fallback_calls
    body = json.loads(fallback_request.content)
    assert body["model"] == "google/gemma-4-31b-it:free"
    assert body["response_format"] == {"type": "json_object"}


async def test_breaker_opens_after_threshold_and_skips_primary():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout=30, clock=clock)
    recorder = Recorder(primary=lambda request: httpx.Response(500))
    router = make_router(recorder, breaker=breaker, max_attempts=1)

    await router.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [make_chunk()])
    assert breaker.state == "closed"
    await router.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [make_chunk()])
    assert breaker.state == "open"
    assert len(recorder.primary_calls) == 2

    # Open circuit: primary is not called at all; fallback serves.
    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )
    assert len(recorder.primary_calls) == 2
    assert result.provider == "openrouter"
    assert len(recorder.fallback_calls) == 3


async def test_half_open_probe_closes_circuit_on_success():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout=30, clock=clock)
    primary_down = {"down": True}

    def primary(request):
        if primary_down["down"]:
            return httpx.Response(500)
        return chat_response(citation_json())

    recorder = Recorder(primary=primary)
    router = make_router(recorder, breaker=breaker, max_attempts=1)

    await router.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [make_chunk()])
    assert breaker.state == "open"

    clock.advance(31)
    primary_down["down"] = False
    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert result.provider == "groq"
    assert breaker.state == "closed"
    assert len(recorder.primary_calls) == 2  # one failed probe + one success


async def test_half_open_failed_probe_reopens_circuit():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout=30, clock=clock)
    recorder = Recorder(primary=lambda request: httpx.Response(503))
    router = make_router(recorder, breaker=breaker, max_attempts=1)

    await router.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [make_chunk()])
    assert breaker.state == "open"

    clock.advance(31)
    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )
    assert result.provider == "openrouter"
    assert breaker.state == "open"

    # A second call right after the failed probe must not reach the primary.
    await router.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [make_chunk()])
    assert len(recorder.primary_calls) == 2  # initial failure + single probe


async def test_all_providers_fail_raises_llm_unavailable():
    recorder = Recorder(
        primary=lambda request: httpx.Response(500),
        fallback=lambda request: httpx.Response(503),
    )
    router = make_router(recorder, max_attempts=1)

    with pytest.raises(LLMUnavailableError, match="all LLM providers failed"):
        await router.synthesize_breaking_changes(
            "httpx", "0.24.0", "0.25.0", [make_chunk()]
        )


async def test_unparseable_primary_output_falls_back():
    recorder = Recorder(
        primary=chat_response("I think there are some breaking changes!"),
        fallback=chat_response(citation_json()),
    )
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert recorder.primary_calls  # primary was tried
    assert result.provider == "openrouter"


async def test_hallucinated_chunk_id_is_returned_with_empty_attribution():
    recorder = Recorder(primary=chat_response(citation_json(chunk_id="invented")))
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk("c1")]
    )

    citation = result.citations[0]
    assert citation.chunk_id == "invented"
    assert citation.release_version == ""
    assert citation.source_url == ""


async def test_empty_chunks_short_circuits_without_http():
    recorder = Recorder()
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", []
    )

    assert result.provider == "none"
    assert result.citations == []
    assert recorder.primary_calls == []


async def test_no_breaking_changes_returns_empty_list():
    content = json.dumps({"breaking_changes": []})
    recorder = Recorder(primary=chat_response(content))
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert result.citations == []
    assert result.provider == "groq"


async def test_unknown_severity_defaults_to_breaking():
    recorder = Recorder(primary=chat_response(citation_json(severity="catastrophic")))
    router = make_router(recorder)

    result = await router.synthesize_breaking_changes(
        "httpx", "0.24.0", "0.25.0", [make_chunk()]
    )

    assert result.citations[0].severity == "breaking"


def test_extract_json_object_handles_prose_and_fences():
    assert _extract_json_object('```json\n{"breaking_changes": []}\n```') == {
        "breaking_changes": []
    }
    assert _extract_json_object('Here you go: {"breaking_changes": []} thanks') == {
        "breaking_changes": []
    }
    with pytest.raises(LLMResponseError):
        _extract_json_object("no json here")


def test_breaker_semantics_directly():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout=10, clock=clock)
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == "closed"
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False
    clock.advance(10)
    assert breaker.allow() is True
    assert breaker.state == "half_open"
    assert breaker.allow() is False  # probe in flight: single admission only
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.allow() is True

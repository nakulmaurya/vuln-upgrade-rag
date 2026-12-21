"""Multi-provider LLM synthesis implementing the core LLMPort contract.

Providers are OpenAI-compatible chat-completions endpoints, so one client
and one payload builder serve both:

- primary: Groq ``openai/gpt-oss-120b`` with strict JSON-schema structured
  outputs (constrained decoding) and low reasoning effort
- fallback: OpenRouter ``google/gemma-4-31b-it:free``, which advertises
  ``response_format`` but not strict ``structured_outputs``; it gets a
  JSON-object response format plus the schema in the prompt, and the reply
  is parsed leniently (code fences / surrounding prose tolerated)

Resilience (DESIGN.md, "LLM Fallback & Circuit Breaker"):
- ``retry_request`` retries only 429/5xx with backoff + jitter
- a per-primary circuit breaker opens after N consecutive failures, fast-
  fails straight to the fallback for ``reset_timeout`` seconds, then lets a
  single half-open probe through and closes again on success

Citations: the model must return ``chunk_id`` values copied from the prompt.
Anything it invents is surfaced to the caller (which strips it through
``core.fusion.validate_citations``); the router never fabricates ids.
``release_version`` / ``source_url`` are resolved from the retrieved chunk
when the id is known, so the model cannot misattribute them.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from depguard.adapters.http_retry import UpstreamRetryError, retry_request
from depguard.core.models import (
    BreakingChangeCitation,
    RetrievalChunk,
    SynthesisResult,
)
from depguard.core.ports import LLMUnavailableError

DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_COMPLETION_TOKENS = 1500
DEFAULT_TEMPERATURE = 0.4
DEFAULT_MAX_CITATIONS = 10
DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_RESET_TIMEOUT_SECONDS = 30.0
MAX_CHUNK_CHARS = 1200

VALID_SEVERITIES = frozenset({"breaking", "deprecation", "behavior_change"})

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "breaking_changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "chunk_id": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["breaking", "deprecation", "behavior_change"],
                    },
                },
                "required": ["summary", "chunk_id", "severity"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["breaking_changes"],
    "additionalProperties": False,
}

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]
CircuitState = Literal["closed", "open", "half_open"]


class LLMResponseError(RuntimeError):
    """A provider returned a non-2xx status or unparseable output."""


@dataclass(frozen=True)
class LLMProvider:
    """One OpenAI-compatible provider configuration."""

    name: str
    base_url: str
    api_key: str
    model: str
    input_price_per_mtok: float = 0.0
    output_price_per_mtok: float = 0.0
    strict_json_schema: bool = True
    extra_body: Mapping[str, Any] = field(default_factory=dict)


def groq_provider(api_key: str, model: str = "openai/gpt-oss-120b") -> LLMProvider:
    """Groq primary: strict structured outputs, low reasoning effort.

    GPT-OSS returns reasoning in a separate field (``reasoning_format`` is
    not supported on these models), so it is disabled to avoid paying for
    tokens we never read. Prices are per 1M tokens, from Groq's model list.
    """
    return LLMProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        model=model,
        input_price_per_mtok=0.33,
        output_price_per_mtok=0.71,
        strict_json_schema=True,
        extra_body={"reasoning_effort": "low", "include_reasoning": False},
    )


def openrouter_provider(
    api_key: str, model: str = "google/gemma-4-31b-it:free"
) -> LLMProvider:
    """OpenRouter fallback: free tier, JSON-object mode (no strict schema)."""
    return LLMProvider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        model=model,
        input_price_per_mtok=0.0,
        output_price_per_mtok=0.0,
        strict_json_schema=False,
    )


class CircuitBreaker:
    """Consecutive-failure breaker: closed -> open -> half_open -> closed."""

    def __init__(
        self,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        reset_timeout: float = DEFAULT_RESET_TIMEOUT_SECONDS,
        clock: ClockFn = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self._threshold = failure_threshold
        self._reset_timeout = reset_timeout
        self._clock = clock
        self._failures = 0
        self._state: CircuitState = "closed"
        self._opened_at = 0.0

    @property
    def state(self) -> CircuitState:
        return self._state

    def allow(self) -> bool:
        """Whether a primary call may proceed (consumes the half-open probe)."""
        if self._state == "closed":
            return True
        if self._state == "open":
            if self._clock() - self._opened_at >= self._reset_timeout:
                self._state = "half_open"
                return True
            return False
        # half_open: exactly one probe was already admitted above and failed
        # or succeeded; a second call must wait for that outcome.
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._state = "closed"

    def record_failure(self) -> None:
        self._failures += 1
        if self._state == "half_open" or self._failures >= self._threshold:
            self._state = "open"
            self._opened_at = self._clock()


class LLMRouter:
    """Bounded JSON synthesis with primary/fallback providers and a breaker."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_attempts: int = 3,
        max_citations: int = DEFAULT_MAX_CITATIONS,
        breaker: CircuitBreaker | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(timeout=timeout_seconds)
        )
        self._owns_client = client is None
        self._max_completion_tokens = max_completion_tokens
        self._temperature = temperature
        self._max_attempts = max_attempts
        self._max_citations = max_citations
        self._breaker = breaker or CircuitBreaker()
        self._sleep = sleep

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    async def aclose(self) -> None:
        """Close the underlying HTTP client if we own it."""
        if self._owns_client:
            await self._client.aclose()

    async def synthesize_breaking_changes(
        self,
        package: str,
        current_version: str,
        target_version: str,
        chunks: list[RetrievalChunk],
    ) -> SynthesisResult:
        if not chunks:
            return SynthesisResult(provider="none")

        messages = self._build_messages(
            package, current_version, target_version, chunks
        )
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        errors: list[str] = []

        for provider in (self._primary, self._fallback):
            if provider is None:
                continue
            is_primary = provider is self._primary
            if is_primary and not self._breaker.allow():
                errors.append(f"{provider.name}: circuit open")
                continue
            try:
                result = await self._call(provider, messages, by_id)
            except (UpstreamRetryError, LLMResponseError, httpx.HTTPError) as exc:
                if is_primary:
                    self._breaker.record_failure()
                errors.append(f"{provider.name}: {exc}")
                continue
            if is_primary:
                self._breaker.record_success()
            return result

        raise LLMUnavailableError(
            "all LLM providers failed: " + "; ".join(errors or ["no providers configured"])
        )

    # -- request building -------------------------------------------------

    def _build_messages(
        self,
        package: str,
        current_version: str,
        target_version: str,
        chunks: list[RetrievalChunk],
    ) -> list[dict[str, str]]:
        context = "\n\n".join(
            f"[{chunk.chunk_id}] ({package} {chunk.release_version}"
            f"{', ' + chunk.heading if chunk.heading else ''})\n"
            f"{chunk.text[:MAX_CHUNK_CHARS]}"
            for chunk in chunks
        )
        prompt = (
            f"You extract breaking changes from changelog excerpts for an upgrade "
            f"of {package} from {current_version} to {target_version}.\n\n"
            "Return ONLY a JSON object with this exact shape:\n"
            '{"breaking_changes": [{"summary": str, "chunk_id": str, '
            '"severity": "breaking" | "deprecation" | "behavior_change"}]}\n\n'
            "Rules:\n"
            "- Cite only the chunk_ids listed below. Never invent an id.\n"
            "- One entry per distinct breaking change, deprecation, or behavior change.\n"
            "- summary: one concrete sentence: what changed and what to do instead.\n"
            "- If the excerpts contain no breaking changes, return "
            '{"breaking_changes": []}.\n\n'
            f"Changelog excerpts:\n{context}"
        )
        # GPT-OSS on Groq is tuned for instructions in the user message, so
        # there is deliberately no system prompt here.
        return [{"role": "user", "content": prompt}]

    def _payload(
        self, provider: LLMProvider, messages: list[dict[str, str]]
    ) -> dict[str, Any]:
        if provider.strict_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "breaking_changes",
                    "strict": True,
                    "schema": RESPONSE_SCHEMA,
                },
            }
        else:
            response_format = {"type": "json_object"}

        payload: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_completion_tokens": self._max_completion_tokens,
            "response_format": response_format,
        }
        payload.update(provider.extra_body)
        return payload

    @staticmethod
    def _headers(provider: LLMProvider) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
            "X-Title": "DepGuard",
        }

    # -- one provider call ------------------------------------------------

    async def _call(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        by_id: dict[str, RetrievalChunk],
    ) -> SynthesisResult:
        payload = self._payload(provider, messages)
        response = await retry_request(
            lambda: self._client.post(
                f"{provider.base_url}/chat/completions",
                json=payload,
                headers=self._headers(provider),
            ),
            max_attempts=self._max_attempts,
            sleep=self._sleep,
        )
        if response.status_code >= 400:
            raise LLMResponseError(
                f"HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"malformed chat completion: {exc}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("empty completion content")

        data = _extract_json_object(content)
        citations = _to_citations(data, by_id, self._max_citations)

        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cost = (
            prompt_tokens * provider.input_price_per_mtok
            + completion_tokens * provider.output_price_per_mtok
        ) / 1_000_000

        return SynthesisResult(
            citations=citations,
            provider=provider.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost, 8),
        )


def _extract_json_object(content: str) -> dict[str, Any]:
    """Parse JSON from strict mode, JSON-object mode, or fenced prose."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise LLMResponseError("completion did not contain a JSON object") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"invalid JSON in completion: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMResponseError("completion JSON is not an object")
    return data


def _to_citations(
    data: dict[str, Any],
    by_id: dict[str, RetrievalChunk],
    max_citations: int,
) -> list[BreakingChangeCitation]:
    items = data.get("breaking_changes")
    if not isinstance(items, list):
        raise LLMResponseError("completion JSON is missing 'breaking_changes'")

    citations: list[BreakingChangeCitation] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or "").strip()
        chunk_id = str(item.get("chunk_id") or "").strip()
        if not summary or not chunk_id:
            continue
        severity = item.get("severity")
        if severity not in VALID_SEVERITIES:
            severity = "breaking"
        chunk = by_id.get(chunk_id)
        citations.append(
            BreakingChangeCitation(
                summary=summary,
                chunk_id=chunk_id,
                release_version=chunk.release_version if chunk else "",
                source_url=chunk.source_url if chunk else "",
                severity=severity,
            )
        )
        if len(citations) >= max_citations:
            break
    return citations

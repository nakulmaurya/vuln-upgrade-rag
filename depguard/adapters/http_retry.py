"""Shared HTTP retry helper: exponential backoff + jitter on 429/5xx only.

Used by every adapter that talks to an upstream HTTP API (OSV, GitHub,
LLM providers). Per DESIGN.md: never retry 400/404 — those are permanent
failures; retry only transient conditions (429 and 5xx) plus transport
errors (connection refused/reset), honoring Retry-After when present.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 0.5
DEFAULT_BACKOFF_CAP = 8.0

SleepFn = Callable[[float], Awaitable[None]]


class UpstreamRetryError(RuntimeError):
    """Raised when a request exhausts all retry attempts."""


async def retry_request(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_BACKOFF_BASE,
    backoff_cap: float = DEFAULT_BACKOFF_CAP,
    sleep: SleepFn = asyncio.sleep,
) -> httpx.Response:
    """Execute an HTTP request with exponential backoff + jitter.

    Returns the first non-retryable response (2xx, 3xx, 400, 404, ...).
    Raises UpstreamRetryError when all attempts are exhausted.
    ``sleep`` is injectable so tests run without real waiting.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_error = "unknown"
    for attempt in range(1, max_attempts + 1):
        retry_after: float | None = None
        try:
            response = await send()
        except httpx.TransportError as exc:
            last_error = f"transport error: {exc}"
        else:
            if response.status_code not in RETRYABLE_STATUS:
                return response
            last_error = f"HTTP {response.status_code}"
            header = response.headers.get("Retry-After")
            if header is not None:
                try:
                    retry_after = float(header)  # seconds form
                except ValueError:
                    retry_after = None  # HTTP-date form: fall back to backoff

        if attempt == max_attempts:
            break

        delay = min(backoff_base * (2 ** (attempt - 1)), backoff_cap)
        delay *= 0.5 + random.random()  # jitter: [0.5x, 1.5x)
        if retry_after is not None:
            delay = max(delay, retry_after)
        await sleep(delay)

    raise UpstreamRetryError(
        f"upstream request failed after {max_attempts} attempts ({last_error})"
    )

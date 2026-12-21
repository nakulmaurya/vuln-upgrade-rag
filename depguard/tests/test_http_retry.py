"""Unit tests for adapters/http_retry.py — response sequences, no real I/O."""

import httpx
import pytest

from depguard.adapters.http_retry import UpstreamRetryError, retry_request


class ScriptedSender:
    """Returns canned httpx responses in order, recording call count."""

    def __init__(self, responses: list[httpx.Response]):
        self.responses = list(responses)
        self.calls = 0

    async def __call__(self) -> httpx.Response:
        self.calls += 1
        return self.responses.pop(0)


class ErrorThenResponse:
    """Raises a transport error N times, then returns a response."""

    def __init__(self, errors: int, response: httpx.Response):
        self.errors_left = errors
        self.response = response
        self.calls = 0

    async def __call__(self) -> httpx.Response:
        self.calls += 1
        if self.errors_left > 0:
            self.errors_left -= 1
            raise httpx.ConnectError("connection refused")
        return self.response


@pytest.fixture
def recorder():
    """Injectable sleep that records delays instead of waiting."""
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    return delays, sleep


def response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status_code=status, headers=headers or {})


async def test_success_returns_immediately(recorder):
    delays, sleep = recorder
    send = ScriptedSender([response(200)])
    resp = await retry_request(send, sleep=sleep)
    assert resp.status_code == 200
    assert send.calls == 1
    assert delays == []


async def test_retries_429_then_succeeds(recorder):
    delays, sleep = recorder
    send = ScriptedSender([response(429), response(200)])
    resp = await retry_request(send, sleep=sleep)
    assert resp.status_code == 200
    assert send.calls == 2
    assert len(delays) == 1


async def test_retries_5xx_chain_then_succeeds(recorder):
    delays, sleep = recorder
    send = ScriptedSender([response(500), response(503), response(200)])
    resp = await retry_request(send, sleep=sleep)
    assert resp.status_code == 200
    assert send.calls == 3
    assert len(delays) == 2


@pytest.mark.parametrize("status", [400, 404, 401, 403, 422])
async def test_never_retries_client_errors(recorder, status):
    delays, sleep = recorder
    send = ScriptedSender([response(status)])
    resp = await retry_request(send, sleep=sleep)
    assert resp.status_code == status
    assert send.calls == 1
    assert delays == []


async def test_raises_after_exhausting_attempts(recorder):
    delays, sleep = recorder
    send = ScriptedSender([response(503), response(503), response(503)])
    with pytest.raises(UpstreamRetryError, match="3 attempts"):
        await retry_request(send, sleep=sleep)
    assert send.calls == 3  # default max_attempts=3
    assert len(delays) == 2  # no sleep after the final attempt


async def test_custom_max_attempts(recorder):
    delays, sleep = recorder
    send = ScriptedSender([response(500), response(500)])
    with pytest.raises(UpstreamRetryError):
        await retry_request(send, max_attempts=2, sleep=sleep)
    assert send.calls == 2


async def test_backoff_grows_exponentially(recorder, monkeypatch):
    delays, sleep = recorder
    # Pin jitter to its maximum (1.5x) for exact assertions.
    monkeypatch.setattr(
        "depguard.adapters.http_retry.random.random", lambda: 1.0
    )
    send = ScriptedSender([response(429), response(429), response(200)])
    await retry_request(send, sleep=sleep)
    # base 0.5: attempt1 -> 0.5*1.5, attempt2 -> 1.0*1.5
    assert delays == [pytest.approx(0.75), pytest.approx(1.5)]


async def test_retry_after_header_is_respected(recorder):
    delays, sleep = recorder
    send = ScriptedSender(
        [response(429, headers={"Retry-After": "2"}), response(200)]
    )
    await retry_request(send, sleep=sleep)
    assert delays[0] >= 2.0


async def test_transport_errors_are_retried(recorder):
    delays, sleep = recorder
    send = ErrorThenResponse(errors=2, response=response(200))
    resp = await retry_request(send, sleep=sleep)
    assert resp.status_code == 200
    assert send.calls == 3
    assert len(delays) == 2


async def test_transport_errors_exhaust_and_raise(recorder):
    delays, sleep = recorder
    send = ErrorThenResponse(errors=99, response=response(200))
    with pytest.raises(UpstreamRetryError, match="transport error"):
        await retry_request(send, sleep=sleep)
    assert send.calls == 3

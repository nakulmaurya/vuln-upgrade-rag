"""Cache decorator that degrades to a no-op cache when the backend fails.

Redis is an optimization, never a dependency: OSV lookups must still work
when Redis is unreachable (local dev without Docker, transient outages).
Wraps any ``CachePort`` and swallows backend errors on ``get`` (-> ``None``,
a cache miss) and ``set`` (-> no-op). Failures are counted in ``errors`` so
telemetry/tests can observe degradation without a logging dependency in the
adapter layer.
"""

from __future__ import annotations

from depguard.core.ports import CachePort


class BestEffortCache(CachePort):
    """Best-effort ``CachePort``: delegate on success, swallow on failure."""

    def __init__(self, inner: CachePort) -> None:
        self._inner = inner
        self._errors = 0

    @property
    def errors(self) -> int:
        """Number of swallowed backend failures (get + set)."""
        return self._errors

    async def get(self, key: str) -> str | None:
        try:
            return await self._inner.get(key)
        except Exception:
            self._errors += 1
            return None

    async def set(self, key: str, value: str, ttl_seconds: int = 3600) -> None:
        try:
            await self._inner.set(key, value, ttl_seconds)
        except Exception:
            self._errors += 1


__all__ = ["BestEffortCache"]

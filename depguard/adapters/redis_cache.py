"""Redis cache-aside adapter implementing the core CachePort.

The redis.asyncio client is constructor-injected: the application layer
(api/main.py, later phase) owns its lifecycle and reads REDIS_URL from the
environment once at startup (Upstash ``rediss://`` in production, local
Docker in development). Values are plain strings (JSON payloads serialized
by the caller), so the adapter stays byte-agnostic.
"""

from __future__ import annotations

from redis.asyncio import Redis

from depguard.core.ports import CachePort


class RedisCache(CachePort):
    """Cache-aside string cache backed by redis.asyncio."""

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def get(self, key: str) -> str | None:
        value = await self._client.get(key)
        if value is None:
            return None
        # redis-py returns bytes unless decode_responses=True; support both.
        return value.decode("utf-8") if isinstance(value, bytes) else value

    async def set(self, key: str, value: str, ttl_seconds: int = 3600) -> None:
        await self._client.set(key, value, ex=ttl_seconds)

"""Real-Redis tests for adapters/redis_cache.py (requires Docker via testcontainers)."""

import asyncio


async def test_miss_returns_none(redis_cache):
    assert await redis_cache.get("osv:missing:2024") is None


async def test_set_get_round_trip(redis_cache):
    payload = '{"vuln_id": "GHSA-1", "package": "requests"}'
    await redis_cache.set("osv:GHSA-1:2024", payload, ttl_seconds=60)
    assert await redis_cache.get("osv:GHSA-1:2024") == payload


async def test_overwrite_last_value_wins(redis_cache):
    await redis_cache.set("k", "first", ttl_seconds=60)
    await redis_cache.set("k", "second", ttl_seconds=60)
    assert await redis_cache.get("k") == "second"


async def test_ttl_expiry(redis_cache):
    await redis_cache.set("ephemeral", "gone-soon", ttl_seconds=1)
    assert await redis_cache.get("ephemeral") == "gone-soon"
    await asyncio.sleep(1.3)
    assert await redis_cache.get("ephemeral") is None


async def test_empty_string_value_round_trips(redis_cache):
    # redis-py treats empty strings as real values (distinct from missing keys)
    await redis_cache.set("empty", "", ttl_seconds=60)
    assert await redis_cache.get("empty") == ""
    assert await redis_cache.get("never-set") is None

"""Shared test fixtures: real Redis via testcontainers (auto-skips if Docker is down)."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session")
def redis_url() -> str:
    """Start a real Redis container once per test session.

    Skips all dependent tests when Docker is unavailable so the suite stays
    green on machines without a running daemon (e.g. CI without Docker).
    """
    external = os.environ.get("REDIS_URL", "")
    if external:
        yield external
        return
    testcontainers_redis = pytest.importorskip(
        "testcontainers.redis", reason="testcontainers[redis] not installed"
    )
    try:
        container = testcontainers_redis.RedisContainer()
        container.start()
    except Exception as exc:  # daemon down, image pull failed, ...
        pytest.skip(f"Docker unavailable; skipping real-Redis tests ({exc})")

    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        yield f"redis://{host}:{port}"
    finally:
        container.stop()


@pytest.fixture
async def redis_cache(redis_url: str):
    """A fresh RedisCache against the session container, flushed per test."""
    from redis.asyncio import Redis as AsyncRedis

    from depguard.adapters.redis_cache import RedisCache

    client = AsyncRedis.from_url(redis_url)
    try:
        await client.flushdb()
        yield RedisCache(client)
    finally:
        await client.aclose()


# Keep the test Qdrant server within one minor version of qdrant-client
# (testcontainers' default image lags far behind and rejects TextQuery).
QDRANT_IMAGE = "qdrant/qdrant:v1.20.4"


def _start_qdrant_container():
    """Build and start the Qdrant container, returning it.

    testcontainers creates its Docker client inside the container constructor,
    so a stopped daemon raises ``docker.errors.DockerException`` before
    ``container.start()`` is ever reached. Keeping construction and start in
    one helper lets the fixture treat both failure modes as "Docker down".
    """
    try:
        try:
            from testcontainers.community.qdrant import QdrantContainer  # new location
        except ImportError:
            from testcontainers.qdrant import QdrantContainer  # deprecated path

        try:
            container = QdrantContainer(image=QDRANT_IMAGE)
        except TypeError:  # older module without an image override
            container = QdrantContainer()
    except ImportError:
        from testcontainers.core.generic import GenericContainer

        container = GenericContainer(QDRANT_IMAGE).with_exposed_ports(6333)
    container.start()
    return container


@pytest.fixture(scope="session")
def qdrant_url() -> str:
    """Start a real Qdrant container once per test session.

    Skips dependent tests when Docker is unavailable (same policy as Redis).
    Prefers the testcontainers Qdrant module; falls back to a generic
    container with the official image.
    """
    external = os.environ.get("QDRANT_URL", "")
    if external:
        yield external
        return
    try:
        container = _start_qdrant_container()
    except Exception as exc:  # daemon down (constructor or start), image pull failed, ...
        pytest.skip(f"Docker unavailable; skipping real-Qdrant tests ({exc})")

    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6333)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest.fixture
def qdrant_client(qdrant_url: str):
    """A QdrantClient per test, dropping the depguard collections on cleanup."""
    from qdrant_client import QdrantClient

    # check_compatibility=False: qdrant-client releases outpace the server
    # image; the APIs we use (dense upsert, payload filters, BM25 TextQuery)
    # are stable across this skew.
    client = QdrantClient(url=qdrant_url, timeout=30.0, check_compatibility=False)
    yield client
    for collection in ("changelogs", "test-changelogs"):
        if client.collection_exists(collection):
            client.delete_collection(collection)
    client.close()

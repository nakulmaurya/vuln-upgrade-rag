"""Tests for Settings, best-effort cache, unavailable LLM and the DI container."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from depguard.api.container import AppContainer, build_container, build_llm
from depguard.api.settings import Settings
from depguard.adapters.best_effort_cache import BestEffortCache
from depguard.adapters.unavailable_llm import UnavailableLLM
from depguard.core.models import RetrievalChunk, SynthesisResult
from depguard.core.ports import CachePort, LLMPort, LLMUnavailableError
from depguard.ingestion.packages import load_packages
from depguard.services.analyze import AnalyzeService


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def test_settings_defaults():
    settings = Settings()
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.qdrant_collection == "changelogs"
    assert settings.osv_base_url == "https://api.osv.dev/v1"
    assert settings.groq_api_key is None
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.openrouter_api_key is None
    assert settings.openrouter_model == "google/gemma-4-31b-it:free"
    assert settings.max_manifest_bytes == 262_144
    assert settings.log_level == "INFO"


def test_settings_are_frozen():
    settings = Settings()
    with pytest.raises(Exception):
        settings.redis_url = "redis://evil:6379/0"  # type: ignore[misc]


def test_settings_from_env_empty_mapping_matches_defaults():
    assert Settings.from_env({}) == Settings()
    assert Settings.from_env() == Settings()


def test_settings_from_env_overrides():
    settings = Settings.from_env(
        {
            "REDIS_URL": "rediss://user:pw@cache.example:6380/1",
            "QDRANT_URL": "https://qdrant.example:6333",
            "QDRANT_COLLECTION": "custom",
            "OSV_BASE_URL": "http://localhost:9999/v1",
            "GROQ_API_KEY": "gsk_live_abc",
            "GROQ_MODEL": "openai/gpt-oss-20b",
            "OPENROUTER_API_KEY": "or_live_xyz",
            "OPENROUTER_MODEL": "some/model:free",
            "MAX_MANIFEST_BYTES": "1024",
            "LOG_LEVEL": "debug",
            "UNRELATED": "ignored",
        }
    )
    assert settings.redis_url == "rediss://user:pw@cache.example:6380/1"
    assert settings.qdrant_url == "https://qdrant.example:6333"
    assert settings.qdrant_collection == "custom"
    assert settings.osv_base_url == "http://localhost:9999/v1"
    assert settings.groq_api_key == "gsk_live_abc"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.openrouter_api_key == "or_live_xyz"
    assert settings.openrouter_model == "some/model:free"
    assert settings.max_manifest_bytes == 1024
    assert settings.log_level == "DEBUG"


def test_settings_from_env_blank_strings_are_unset():
    settings = Settings.from_env(
        {
            "REDIS_URL": "   ",
            "GROQ_API_KEY": "",
            "OPENROUTER_API_KEY": "  ",
            "MAX_MANIFEST_BYTES": " ",
            "LOG_LEVEL": "",
        }
    )
    assert settings == Settings()


def test_settings_from_env_invalid_max_bytes_raises():
    with pytest.raises(ValueError):
        Settings.from_env({"MAX_MANIFEST_BYTES": "lots"})


def test_settings_repr_hides_secrets():
    settings = Settings(
        groq_api_key="gsk_secret_value",
        openrouter_api_key="or_secret_value",
        redis_url="redis://user:redis-password@host:6379/0",
    )
    rendered = repr(settings)
    assert "gsk_secret_value" not in rendered
    assert "or_secret_value" not in rendered


# --------------------------------------------------------------------------
# BestEffortCache
# --------------------------------------------------------------------------


class FakeCache:
    def __init__(self, *, get_error=None, set_error=None):
        self.get_error = get_error
        self.set_error = set_error
        self.store: dict[str, str] = {}
        self.set_calls: list[tuple[str, str, int]] = []

    async def get(self, key: str) -> str | None:
        if self.get_error is not None:
            raise self.get_error
        return self.store.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int = 3600) -> None:
        if self.set_error is not None:
            raise self.set_error
        self.set_calls.append((key, value, ttl_seconds))
        self.store[key] = value


async def test_best_effort_cache_delegates_on_success():
    inner = FakeCache()
    cache = BestEffortCache(inner)
    assert isinstance(cache, CachePort)

    await cache.set("k", "v", 60)
    assert inner.set_calls == [("k", "v", 60)]
    assert await cache.get("k") == "v"
    assert cache.errors == 0


async def test_best_effort_cache_swallows_get_errors():
    cache = BestEffortCache(FakeCache(get_error=ConnectionError("redis down")))
    assert await cache.get("k") is None


async def test_best_effort_cache_swallows_set_errors():
    cache = BestEffortCache(FakeCache(set_error=TimeoutError("slow")))
    await cache.set("k", "v")  # must not raise
    assert await cache.get("k") is None


async def test_best_effort_cache_default_ttl_is_forwarded():
    inner = FakeCache()
    await BestEffortCache(inner).set("k", "v")
    assert inner.set_calls[0][2] == 3600


# --------------------------------------------------------------------------
# UnavailableLLM
# --------------------------------------------------------------------------


async def test_unavailable_llm_raises_llm_unavailable_error():
    llm = UnavailableLLM()
    assert isinstance(llm, LLMPort)

    chunk = RetrievalChunk(
        chunk_id="c1",
        package="httpx",
        release_version="0.25.0",
        version_int=25_000,
        heading="Breaking Changes",
        text="The app argument was removed.",
        source_url="https://example.test/httpx/0.25.0",
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        await llm.synthesize_breaking_changes("httpx", "0.24.0", "0.25.0", [chunk])
    assert isinstance(excinfo.value, RuntimeError)
    assert str(excinfo.value)


async def test_unavailable_llm_aclose_is_noop():
    await UnavailableLLM().aclose()


# --------------------------------------------------------------------------
# Container wiring
# --------------------------------------------------------------------------


class Record:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.closed: set[str] = set()


def test_build_llm_without_keys_returns_unavailable_llm():
    assert isinstance(build_llm(Settings()), UnavailableLLM)


def test_build_llm_groq_primary_with_openrouter_fallback(monkeypatch):
    import depguard.api.container as container_mod

    calls = {}

    def fake_router(primary, fallback=None):
        calls["primary"] = primary
        calls["fallback"] = fallback
        return SimpleNamespace(primary=primary, fallback=fallback)

    monkeypatch.setattr(container_mod, "LLMRouter", fake_router)
    monkeypatch.setattr(container_mod, "groq_provider", lambda key, model: ("groq", key, model))
    monkeypatch.setattr(
        container_mod, "openrouter_provider", lambda key, model: ("openrouter", key, model)
    )

    settings = Settings(groq_api_key="g1", openrouter_api_key="o1")
    assert build_llm(settings).primary == ("groq", "g1", settings.groq_model)
    assert calls["fallback"] == ("openrouter", "o1", settings.openrouter_model)


def test_build_llm_groq_only_has_no_fallback(monkeypatch):
    import depguard.api.container as container_mod

    captured = {}
    monkeypatch.setattr(
        container_mod,
        "LLMRouter",
        lambda primary, fallback=None: captured.setdefault(
            "router", SimpleNamespace(primary=primary, fallback=fallback)
        ),
    )
    monkeypatch.setattr(container_mod, "groq_provider", lambda key, model: ("groq", key))

    router = build_llm(Settings(groq_api_key="g1"))
    assert router.primary == ("groq", "g1")
    assert router.fallback is None


def test_build_llm_openrouter_only_is_primary(monkeypatch):
    import depguard.api.container as container_mod

    monkeypatch.setattr(
        container_mod,
        "LLMRouter",
        lambda primary, fallback=None: SimpleNamespace(primary=primary, fallback=fallback),
    )
    monkeypatch.setattr(container_mod, "openrouter_provider", lambda key, model: ("openrouter", key))

    router = build_llm(Settings(openrouter_api_key="o1"))
    assert router.primary == ("openrouter", "o1")
    assert router.fallback is None


async def test_build_container_wires_real_stack_via_fakes(monkeypatch):
    import depguard.api.container as container_mod

    record = Record()

    class FakeRedisClient:
        def __init__(self, url):
            record.redis_url = url

        async def aclose(self):
            record.closed.add("redis")

    def fake_from_url(url):
        return FakeRedisClient(url)

    class FakeOSV:
        def __init__(self, cache, *, base_url):
            record.osv_cache = cache
            record.osv_base_url = base_url

        async def aclose(self):
            record.closed.add("osv")

    class FakeQdrant:
        def __init__(self, url, timeout, check_compatibility):
            record.qdrant_args = (url, timeout, check_compatibility)

        async def close(self):
            record.closed.add("qdrant")

    class FakeEmbedder:
        def __init__(self):
            pass

    class FakeStore:
        def __init__(self, client, embedder, collection):
            record.store_args = (type(client).__name__, type(embedder).__name__, collection)

    class FakeReranker:
        def __init__(self):
            pass

    class FakeLLM:
        async def aclose(self):
            record.closed.add("llm")

    monkeypatch.setattr(
        container_mod, "redis_asyncio", SimpleNamespace(from_url=fake_from_url)
    )
    monkeypatch.setattr(container_mod, "OSVClient", FakeOSV)
    monkeypatch.setattr(container_mod, "AsyncQdrantClient", FakeQdrant)
    monkeypatch.setattr(container_mod, "OnnxEmbedder", FakeEmbedder)
    monkeypatch.setattr(container_mod, "QdrantSearchStore", FakeStore)
    monkeypatch.setattr(container_mod, "OnnxReranker", FakeReranker)
    monkeypatch.setattr(container_mod, "build_llm", lambda settings: FakeLLM())

    settings = Settings(redis_url="redis://fake:6379/3", qdrant_url="http://fake:6333")
    container = await build_container(settings)

    assert isinstance(container, AppContainer)
    assert isinstance(container.service, AnalyzeService)
    assert container.indexed_packages == len(load_packages())
    assert record.redis_url == "redis://fake:6379/3"
    assert record.osv_base_url == settings.osv_base_url
    assert isinstance(record.osv_cache, BestEffortCache)
    assert record.qdrant_args == ("http://fake:6333", 30.0, False)
    assert record.store_args == ("FakeQdrant", "FakeEmbedder", settings.qdrant_collection)

    await container.aclose()
    assert record.closed == {"osv", "llm", "qdrant", "redis"}


async def test_container_aclose_tolerates_errors_and_missing_methods():
    class Exploding:
        async def aclose(self):
            raise RuntimeError("already closed")

        async def close(self):
            raise RuntimeError("already closed")

    container = AppContainer(
        service=object(),
        indexed_packages=0,
        osv=Exploding(),
        llm=None,
        qdrant=Exploding(),
        redis=Exploding(),
    )
    await container.aclose()  # must not raise

    # Minimal container: only the required fields.
    await AppContainer(service=object(), indexed_packages=0).aclose()


async def test_container_aclose_is_idempotent():
    record = Record()

    class Once:
        async def aclose(self):
            record.events.append("close")
            record.closed.add("once")

    container = AppContainer(service=object(), indexed_packages=0, osv=Once())
    await container.aclose()
    await container.aclose()
    assert record.events == ["close"]

"""Composition root: builds the real adapter stack and owns its lifecycle.

This is the only module that knows concrete adapters, so ``services/`` stays
port-only and tests can inject fakes. ``create_app`` calls
``build_container`` in its lifespan (unless a service is injected) and awaits
``container.aclose()`` on shutdown.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import structlog
from qdrant_client import AsyncQdrantClient
from redis import asyncio as redis_asyncio

from depguard.adapters.best_effort_cache import BestEffortCache
from depguard.adapters.llm_router import LLMRouter, groq_provider, openrouter_provider
from depguard.adapters.onnx_reranker import OnnxReranker
from depguard.adapters.osv_client import OSVClient
from depguard.adapters.redis_cache import RedisCache
from depguard.adapters.search_store import QdrantSearchStore
from depguard.adapters.unavailable_llm import UnavailableLLM
from depguard.api.settings import Settings
from depguard.ingestion.embedder import OnnxEmbedder
from depguard.ingestion.packages import load_packages
from depguard.services.analyze import AnalyzeService

QDRANT_TIMEOUT_SECONDS = 30.0

log = structlog.get_logger("depguard.api.container")


@dataclass
class AppContainer:
    """Everything the app needs at runtime plus what must be closed on exit."""

    service: object
    indexed_packages: int
    osv: object | None = None
    llm: object | None = None
    qdrant: object | None = None
    redis: object | None = None
    _closed: bool = field(default=False, repr=False, compare=False)

    async def aclose(self) -> None:
        """Close owned resources in reverse-ish order; never raises, idempotent."""
        if self._closed:
            return
        self._closed = True
        await _close_quietly("redis", self.redis, "aclose")
        await _close_quietly("qdrant", self.qdrant, "close")
        await _close_quietly("llm", self.llm, "aclose")
        await _close_quietly("osv", self.osv, "aclose")


async def _close_quietly(resource: str, obj: object | None, method: str) -> None:
    """Best-effort shutdown: missing methods are skipped, errors are logged."""
    if obj is None:
        return
    close = getattr(obj, method, None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        log.warning(
            "resource_close_failed",
            resource=resource,
            error_type=type(exc).__name__,
        )


def build_llm(settings: Settings) -> object:
    """Select the LLM port implementation from configured API keys.

    - Groq key: Groq primary, OpenRouter fallback if configured.
    - OpenRouter key only: OpenRouter primary, no fallback.
    - No keys: ``UnavailableLLM`` so the service abstains per package and the
      deterministic CVE/target results still ship.
    """
    if settings.groq_api_key:
        fallback = (
            openrouter_provider(settings.openrouter_api_key, model=settings.openrouter_model)
            if settings.openrouter_api_key
            else None
        )
        return LLMRouter(
            primary=groq_provider(settings.groq_api_key, model=settings.groq_model),
            fallback=fallback,
        )
    if settings.openrouter_api_key:
        return LLMRouter(
            primary=openrouter_provider(
                settings.openrouter_api_key, model=settings.openrouter_model
            )
        )
    return UnavailableLLM()


async def build_container(settings: Settings) -> AppContainer:
    """Construct the production adapter stack.

    Construction is cheap-ish (ONNX sessions load here; embeddings/rerank are
    lazy per call). Failures propagate to the lifespan so the app can start
    degraded instead of crashing.
    """
    # Redis is an optimization only: BestEffortCache keeps OSV working when
    # the cache backend is unreachable.
    redis_client = redis_asyncio.from_url(settings.redis_url)
    cache = BestEffortCache(RedisCache(redis_client))
    osv = OSVClient(cache, base_url=settings.osv_base_url)

    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        timeout=QDRANT_TIMEOUT_SECONDS,
        check_compatibility=False,
    )
    embedder = OnnxEmbedder()
    store = QdrantSearchStore(qdrant, embedder, collection=settings.qdrant_collection)
    reranker = OnnxReranker()
    llm = build_llm(settings)

    packages = load_packages()
    service = AnalyzeService(
        osv,
        store,
        reranker,
        llm,
        {entry.name for entry in packages},
    )

    return AppContainer(
        service=service,
        indexed_packages=len(packages),
        osv=osv,
        llm=llm,
        qdrant=qdrant,
        redis=redis_client,
    )


__all__ = ["AppContainer", "QDRANT_TIMEOUT_SECONDS", "build_container", "build_llm"]

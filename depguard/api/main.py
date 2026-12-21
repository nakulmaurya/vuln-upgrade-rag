"""FastAPI application factory, lifecycle and request middleware.

Run with::

    uvicorn depguard.api.main:app --host 0.0.0.0 --port 8000

Importing this module builds the ASGI app object only: it does NOT read the
environment or touch models/adapters. All of that happens in the lifespan
(settings resolution, ``configure_logging``, container construction), so
import stays side-effect free and a startup failure (missing models, bad
config) leaves the app serving with ``GET /v1/health`` = degraded and
``POST /v1/analyze`` = 503 instead of crashing the process.
"""

from __future__ import annotations

import inspect
import re
import time
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from depguard.api import routes as routes_mod
from depguard.api.container import AppContainer, build_container
from depguard.api.errors import register_exception_handlers
from depguard.api.logging import configure_logging
from depguard.api.settings import Settings
from depguard.ingestion.packages import load_packages

REQUEST_ID_HEADER = "X-Request-ID"
SERVER_TIMING_HEADER = "Server-Timing"
# Incoming client request ids are accepted only in this boring shape.
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")

DEFAULT_INDEXED_PACKAGES = 38  # fallback if the registry cannot be read


def resolve_request_id(incoming: str | None) -> str:
    """Use a well-formed incoming X-Request-ID, else generate a fresh one."""
    if incoming is not None and _REQUEST_ID_RE.fullmatch(incoming):
        return incoming
    return uuid4().hex


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _log_request_completed(
    request_id: str,
    request: Request,
    status_code: int,
    duration_ms: float,
    **extra: Any,
) -> None:
    """Exactly one event per request; never includes body/headers/query."""
    structlog.get_logger("depguard.api.request").info(
        "request_completed",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=status_code,
        duration_ms=round(duration_ms, 3),
        **extra,
    )


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns the request id, adds timing headers, emits one log event."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # The outer ServerErrorMiddleware renders the 500 envelope; log the
            # event here (type only - exception text may embed request data).
            _log_request_completed(
                request_id,
                request,
                500,
                _elapsed_ms(started),
                error_type=type(exc).__name__,
            )
            raise
        duration_ms = _elapsed_ms(started)
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers[SERVER_TIMING_HEADER] = f"app;dur={duration_ms:.1f}"
        _log_request_completed(request_id, request, response.status_code, duration_ms)
        return response


async def _close_container(app: FastAPI, container: object) -> None:
    aclose = getattr(container, "aclose", None)
    if not callable(aclose):
        return
    try:
        result = aclose()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        structlog.get_logger("depguard.api").warning(
            "container_close_failed", error_type=type(exc).__name__
        )


def create_app(
    settings: Settings | None = None,
    *,
    service: object | None = None,
    container_factory: Any = None,
    indexed_packages: int | None = None,
) -> FastAPI:
    """Build the ASGI app.

    Args:
        settings: explicit settings; when ``None`` they are read from the
            environment inside the lifespan (never at import time).
        service: pre-built AnalyzeService-compatible object (tests / evals).
            When given, no adapters are constructed and the app is ready as
            soon as the lifespan starts.
        container_factory: ``Callable[[Settings], AppContainer | Awaitable]``
            overriding :func:`build_container`.
        indexed_packages: registry size override (defaults to the curated
            registry length, or the container's count).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved = app.state.settings
        if resolved is None:
            resolved = Settings.from_env()
            app.state.settings = resolved
        configure_logging(resolved.log_level)

        if service is not None:
            app.state.service = service
            app.state.indexed_packages = int(
                indexed_packages
                if indexed_packages is not None
                else _registry_size()
            )
            app.state.ready = True
            app.state.startup_error = None
        else:
            factory = container_factory or build_container
            try:
                container = factory(resolved)
                if inspect.isawaitable(container):
                    container = await container
                if container is None or getattr(container, "service", None) is None:
                    raise RuntimeError("container factory returned no service")
                app.state.container = container
                app.state.service = container.service
                app.state.indexed_packages = int(container.indexed_packages)
                app.state.ready = True
                app.state.startup_error = None
            except Exception as exc:
                # Remember type + message for diagnostics, but never expose it
                # to clients (health returns a generic detail string).
                app.state.container = None
                app.state.service = None
                app.state.indexed_packages = 0
                app.state.ready = False
                app.state.startup_error = f"{type(exc).__name__}: {exc}"
                # Type only: exception messages can embed DSNs/credentials.
                structlog.get_logger("depguard.api").error(
                    "startup_failed", error_type=type(exc).__name__
                )
        try:
            yield
        finally:
            container = getattr(app.state, "container", None)
            if container is not None:
                await _close_container(app, container)

    app = FastAPI(
        title="DepGuard API",
        version=routes_mod.API_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    # State defaults so routes/handlers can rely on the attributes existing
    # even before the lifespan runs.
    app.state.settings = settings
    app.state.service = None
    app.state.ready = False
    app.state.startup_error = None
    app.state.indexed_packages = 0
    app.state.container = None

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(routes_mod.v1_router)
    app.include_router(routes_mod.root_router)

    static_dir = routes_mod.STATIC_DIR
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    return app


def _registry_size() -> int:
    """Curated package count for health reporting; never fatal."""
    try:
        return len(load_packages())
    except Exception:
        return DEFAULT_INDEXED_PACKAGES


# Module-level ASGI app for ``uvicorn depguard.api.main:app``. Creation is
# side-effect free: env vars are read and models/adapters built in lifespan.
app = create_app()


__all__ = [
    "REQUEST_ID_HEADER",
    "RequestContextMiddleware",
    "app",
    "create_app",
    "resolve_request_id",
]

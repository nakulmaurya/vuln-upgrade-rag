"""HTTP routes: POST /v1/analyze, GET /v1/health, GET /v1/samples, GET /.

Thin transport only: validation, limits, error mapping and JSON shapes. All
business logic lives behind ``app.state.service`` (``services/analyze.py``)
which is injected by ``api/main.py`` at startup.

Response contracts (see design.md section 4):
- POST /v1/analyze -> the exact ``UpgradeReport`` JSON object (no wrapper)
- GET  /v1/health  -> always 200: {"status", "version", "indexed_packages",
                     "service_ready", "detail"}
- GET  /v1/samples -> JSON array of 3 sample manifests
- every error      -> {"error": {"code", "message", "request_id"}}
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from depguard.api.errors import error_response, request_id_of
from depguard.api.samples import SAMPLES
from depguard.api.settings import Settings
from depguard.core.models import UpgradeReport
from depguard.core.parser import parse_manifest

API_VERSION = "1.0.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"

HEALTH_DEGRADED_DETAIL = "analyze pipeline is not initialized"
_PATH_SEPARATORS = ("/", "\\", "\x00")

log = structlog.get_logger("depguard.api.routes")

v1_router = APIRouter(prefix="/v1", tags=["v1"])
root_router = APIRouter(include_in_schema=False)


# --------------------------------------------------------------------------
# schemas (extra="forbid" => unknown keys are rejected, not silently ignored)
# --------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(default="requirements.txt", min_length=1, max_length=255)
    content: str = Field(min_length=1)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    indexed_packages: int
    service_ready: bool
    detail: str | None = None


class SampleManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    filename: str
    description: str
    content: str


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _state(request: Request):
    return request.app.state


def _settings(request: Request) -> Settings:
    """Resolved settings (set in lifespan; defaults if lifespan never ran)."""
    settings = getattr(_state(request), "settings", None)
    return settings if isinstance(settings, Settings) else Settings()


def _is_service_ready(request: Request) -> bool:
    state = _state(request)
    return bool(getattr(state, "ready", False)) and getattr(state, "service", None) is not None


def validate_filename(filename: str) -> str | None:
    """Return an error message if ``filename`` is not an accepted manifest name.

    Accepts plain names ending in ``.txt`` (case-insensitive) or exactly
    ``pyproject.toml``. Path separators are rejected outright: the name is a
    label for the parser, never a filesystem path.
    """
    if any(sep in filename for sep in _PATH_SEPARATORS) or filename in (".", ".."):
        return "filename must be a plain manifest name without path separators"
    lowered = filename.lower()
    if lowered.endswith(".txt") or lowered == "pyproject.toml":
        return None
    return "unsupported manifest filename; use a .txt requirements file or pyproject.toml"


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------


@v1_router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness/readiness probe: always HTTP 200, degraded state in the body."""
    state = _state(request)
    ready = _is_service_ready(request)
    indexed = int(getattr(state, "indexed_packages", 0) or 0)
    if ready:
        return HealthResponse(
            status="ok",
            version=API_VERSION,
            indexed_packages=indexed,
            service_ready=True,
            detail=None,
        )
    return HealthResponse(
        status="degraded",
        version=API_VERSION,
        indexed_packages=indexed,
        service_ready=False,
        detail=HEALTH_DEGRADED_DETAIL,
    )


@v1_router.get("/samples", response_model=list[SampleManifest])
async def samples() -> list[SampleManifest]:
    """The three pre-loaded demo manifests."""
    return [SampleManifest(**sample.to_dict()) for sample in SAMPLES]


@v1_router.post("/analyze", response_model=UpgradeReport)
async def analyze(payload: AnalyzeRequest, request: Request) -> Response | UpgradeReport:
    """Run the full analyze pipeline for one manifest."""
    request_id = request_id_of(request)
    settings = _settings(request)

    service = getattr(_state(request), "service", None)
    if service is None or not _is_service_ready(request):
        return error_response(
            503,
            "service_unavailable",
            "analyze pipeline is not initialized; try again shortly",
            request_id,
        )

    filename = payload.filename.strip()
    name_error = validate_filename(filename)
    if name_error is not None:
        return error_response(400, "unsupported_manifest", name_error, request_id)

    size_bytes = len(payload.content.encode("utf-8"))
    if size_bytes > settings.max_manifest_bytes:
        return error_response(
            413,
            "manifest_too_large",
            f"manifest exceeds the {settings.max_manifest_bytes} byte limit",
            request_id,
        )

    # Reject malformed manifests (e.g. invalid TOML) before touching the
    # pipeline, so the failure maps to a deterministic 400.
    try:
        parse_manifest(filename, payload.content)
    except ValueError:
        return error_response(
            400,
            "invalid_manifest",
            "manifest could not be parsed; check the file syntax",
            request_id,
        )

    try:
        report = await service.analyze(filename, payload.content, request_id)
    except ValueError:
        return error_response(
            400,
            "invalid_manifest",
            "manifest could not be parsed; check the file syntax",
            request_id,
        )
    except Exception as exc:
        # Log the type only: exception text may embed request data/secrets.
        log.error(
            "analyze_failed",
            request_id=request_id,
            error_type=type(exc).__name__,
        )
        return error_response(
            500,
            "internal_error",
            "internal server error",
            request_id,
        )
    return report


@root_router.get("/")
async def index(request: Request) -> Response:
    """Serve the frontend single page, or a JSON error when it is not built."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        return error_response(
            503,
            "frontend_unavailable",
            "frontend is not available",
            request_id_of(request),
        )
    return FileResponse(index_path, media_type="text/html")


__all__ = [
    "API_VERSION",
    "AnalyzeRequest",
    "HealthResponse",
    "SampleManifest",
    "analyze",
    "health",
    "index",
    "root_router",
    "samples",
    "v1_router",
    "validate_filename",
]

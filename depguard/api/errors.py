"""Uniform JSON error envelope + exception handlers for every failure path.

Shape (always, including FastAPI validation errors, 404s, 405s and 500s)::

    {"error": {"code": str, "message": str, "request_id": str}}

Rules:
- ``request_id`` is the middleware-assigned id (also in the ``X-Request-ID``
  response header), never a freshly invented one when state is available.
- Messages are generic and safe: no stack traces, no upstream error text, no
  raw request values echoed back, no credentials or internal hosts.
- Unhandled exceptions are logged server-side with request_id + error type
  only (never the message, which may embed untrusted input).
"""

from __future__ import annotations

import re
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

_STATUS_CODE_MAP: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    422: "invalid_request",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}

_DEFAULT_MESSAGES: dict[int, str] = {
    400: "bad request",
    401: "unauthorized",
    403: "forbidden",
    404: "resource not found",
    405: "method not allowed",
    409: "conflict",
    413: "payload too large",
    422: "request validation failed",
    429: "too many requests",
    500: "internal server error",
    503: "service unavailable",
}

MAX_VALIDATION_DETAILS = 5
# Loc segments are field names from the request; keep only boring identifiers
# so an attacker-chosen key can never be reflected into an error message.
_SAFE_LOC_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")


def request_id_of(request: Request) -> str:
    """The middleware-assigned request id (falls back to a fresh uuid)."""
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    return uuid4().hex


def error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build the uniform error envelope response."""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers=headers,
    )


def summarize_validation_errors(errors: list[dict]) -> str:
    """Concise validation message built only from locations + pydantic msgs.

    ``input``/``ctx`` from pydantic errors are deliberately dropped so raw
    request values never get echoed back.
    """
    parts: list[str] = []
    for err in errors[:MAX_VALIDATION_DETAILS]:
        raw_loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        safe_loc = [
            part if _SAFE_LOC_RE.match(part) else "?"
            for part in raw_loc
            if part != "?"
        ]
        where = ".".join(safe_loc) if safe_loc and "?" not in safe_loc else "request"
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{where}: {msg}")
    if not parts:
        return "request validation failed"
    return "request validation failed (" + "; ".join(parts) + ")"


def register_exception_handlers(app: FastAPI) -> None:
    """Install envelope-producing handlers on the app."""

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(
            422,
            "invalid_request",
            summarize_validation_errors(list(exc.errors())),
            request_id_of(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        status_code = int(exc.status_code)
        code = _STATUS_CODE_MAP.get(status_code, "http_error")
        detail = exc.detail if isinstance(exc.detail, str) and exc.detail else None
        message = detail or _DEFAULT_MESSAGES.get(status_code, "request failed")
        return error_response(
            status_code,
            code,
            message,
            request_id_of(request),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        structlog.get_logger("depguard.api.errors").error(
            "unhandled_exception",
            request_id=request_id_of(request),
            error_type=type(exc).__name__,
        )
        return error_response(
            500,
            "internal_error",
            "internal server error",
            request_id_of(request),
        )


__all__ = [
    "error_response",
    "register_exception_handlers",
    "request_id_of",
    "summarize_validation_errors",
]

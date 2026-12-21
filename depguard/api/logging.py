"""structlog JSON-lines configuration for the API layer.

One JSON object per line on stdout: {"timestamp", "level", "event", ...}.
Idempotent: repeated calls with the same level are a no-op, so creating many
FastAPI apps in tests does not reconfigure logging each time.

Privacy: callers must never pass manifest contents, request bodies, headers
or API keys as log fields (only request_id, method, path, status, timings).
"""

from __future__ import annotations

import logging
from typing import TextIO

import structlog

_configured_level: str | None = None


def _level_value(level: str) -> int:
    """Resolve a level name to its numeric value, or raise ValueError."""
    mapping = logging.getLevelNamesMapping()
    value = mapping.get(level)
    if value is None:
        raise ValueError(f"unknown log level: {level!r}")
    return int(value)


def configure_logging(
    level: str = "INFO",
    *,
    force: bool = False,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog for JSON lines.

    ``stream`` is a test seam (default ``sys.stdout``); passing it always
    reconfigures and never marks the level as configured.
    """
    global _configured_level

    normalized = str(level).strip().upper()
    level_value = _level_value(normalized)
    if stream is None and not force and _configured_level == normalized:
        return

    logger_factory = (
        structlog.PrintLoggerFactory(file=stream)
        if stream is not None
        else structlog.PrintLoggerFactory()
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_value),
        logger_factory=logger_factory,
        cache_logger_on_first_use=False,
    )
    if stream is None:
        _configured_level = normalized


__all__ = ["configure_logging"]

"""Runtime configuration for the API layer, read once from the environment.

Plain frozen dataclass (no pydantic-settings dependency). Secrets are excluded
from ``repr`` so they never end up in logs/tracebacks. Blank environment
values are treated as unset (``None`` for optional keys, default otherwise).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION = "changelogs"
DEFAULT_OSV_BASE_URL = "https://api.osv.dev/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_MAX_MANIFEST_BYTES = 262_144  # 256 KiB
DEFAULT_LOG_LEVEL = "INFO"


@dataclass(frozen=True)
class Settings:
    """Process configuration (see ``from_env`` for the env var names)."""

    redis_url: str = DEFAULT_REDIS_URL
    qdrant_url: str = DEFAULT_QDRANT_URL
    qdrant_collection: str = DEFAULT_QDRANT_COLLECTION
    osv_base_url: str = DEFAULT_OSV_BASE_URL
    groq_api_key: str | None = field(default=None, repr=False)
    groq_model: str = DEFAULT_GROQ_MODEL
    openrouter_api_key: str | None = field(default=None, repr=False)
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES
    log_level: str = DEFAULT_LOG_LEVEL

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from a mapping (defaults to ``os.environ``).

        Blank/whitespace-only values are treated as unset.
        """
        source = os.environ if env is None else env

        def get(name: str) -> str | None:
            raw = source.get(name)
            if raw is None:
                return None
            stripped = raw.strip()
            return stripped or None

        max_bytes = DEFAULT_MAX_MANIFEST_BYTES
        raw_max = get("MAX_MANIFEST_BYTES")
        if raw_max is not None:
            try:
                max_bytes = int(raw_max)
            except ValueError as exc:
                raise ValueError(
                    "MAX_MANIFEST_BYTES must be a positive integer"
                ) from exc
            if max_bytes < 1:
                raise ValueError("MAX_MANIFEST_BYTES must be a positive integer")

        return cls(
            redis_url=get("REDIS_URL") or DEFAULT_REDIS_URL,
            qdrant_url=get("QDRANT_URL") or DEFAULT_QDRANT_URL,
            qdrant_collection=get("QDRANT_COLLECTION") or DEFAULT_QDRANT_COLLECTION,
            osv_base_url=get("OSV_BASE_URL") or DEFAULT_OSV_BASE_URL,
            groq_api_key=get("GROQ_API_KEY"),
            groq_model=get("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
            openrouter_api_key=get("OPENROUTER_API_KEY"),
            openrouter_model=get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL,
            max_manifest_bytes=max_bytes,
            log_level=(get("LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper(),
        )


__all__ = ["Settings"]

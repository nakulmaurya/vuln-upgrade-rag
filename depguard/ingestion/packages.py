"""Curated package registry loader: packages.json -> validated PackageEntry objects.

The registry is plain data: adding a package means adding one JSON entry,
then running `python -m depguard.ingestion.fetch_releases --only <name>`
and `python -m depguard.ingestion.indexer --only <name>`. No code changes.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, field_validator

from depguard.core.parser import normalize_name

PACKAGES_FILE = Path(__file__).resolve().parent / "packages.json"

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class PackageEntry(BaseModel):
    """One curated package: PyPI name (PEP 503 normalized) + GitHub repo."""

    name: str
    repo: str
    domain: str = ""

    @field_validator("name")
    @classmethod
    def _name_is_normalized(cls, value: str) -> str:
        normalized = normalize_name(value)
        if normalized != value:
            raise ValueError(
                f"package name {value!r} must be PEP 503 normalized (use {normalized!r})"
            )
        return value

    @field_validator("repo")
    @classmethod
    def _repo_is_owner_slash_repo(cls, value: str) -> str:
        if not _REPO_RE.match(value):
            raise ValueError(f"repo {value!r} must look like 'owner/repo'")
        return value


@lru_cache(maxsize=1)
def load_packages() -> list[PackageEntry]:
    """Load and validate the full curated registry (cached per process)."""
    data = json.loads(PACKAGES_FILE.read_text(encoding="utf-8"))
    packages = [PackageEntry.model_validate(entry) for entry in data["packages"]]

    seen: set[str] = set()
    for entry in packages:
        if entry.name in seen:
            raise ValueError(f"duplicate package entry in registry: {entry.name}")
        seen.add(entry.name)
    return packages


def find_package(name: str) -> PackageEntry | None:
    """Case/underscore-insensitive lookup by PyPI name."""
    normalized = normalize_name(name)
    return next((entry for entry in load_packages() if entry.name == normalized), None)

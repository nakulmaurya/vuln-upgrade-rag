"""Three pre-loaded sample manifests served by ``GET /v1/samples``.

Static data only (no I/O). Each entry is a realistic, exactly-pinned manifest
so the zero-login demo can analyze something with one click:

1. ``legacy-flask-api``     requirements.txt - old pins known to carry CVEs
2. ``async-microservices``  requirements.txt - mixed vulnerable/clean pins plus
                            an intentionally unpinned specifier to showcase the
                            parser's lower-bound assumption + warning
3. ``modern-fastapi-app``   pyproject.toml (PEP 621 ``[project]`` table)

Every package name is PEP 503 normalized or a real PyPI name; the curated
registry (``depguard/ingestion/packages.json``) covers most of them, and the
parser normalizes the rest.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    """One pre-loaded manifest."""

    id: str
    name: str
    filename: str
    description: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "filename": self.filename,
            "description": self.description,
            "content": self.content,
        }


_LEGACY_FLASK_API = """# Legacy Flask API service (pinned 2021 - do not edit by hand)
Flask==1.1.2
Jinja2==2.11.3
Werkzeug==1.0.1
requests==2.25.1
urllib3==1.26.4
PyYAML==5.3.1
"""

_ASYNC_MICROSERVICES = """# Async microservices worker
httpx==0.23.0
aiohttp==3.8.1
celery==5.2.0
pydantic==1.10.2
SQLAlchemy==1.4.0
cryptography==3.3.2
redis==4.3.4

# Unpinned on purpose: parsed as >= 0.20 with a warning
uvicorn>=0.20
"""

_MODERN_FASTAPI_APP = """[project]
name = "depguard-sample-service"
version = "0.3.0"
description = "Sample FastAPI service with pinned dependencies"
requires-python = ">=3.11"
dependencies = [
    "fastapi==0.95.0",
    "pydantic==1.10.12",
    "starlette==0.27.0",
    "sqlalchemy>=1.4.0,<2.0",
    "httpx==0.24.0",
]

[project.optional-dependencies]
dev = ["pytest==7.4.0"]
"""

SAMPLES: tuple[Sample, ...] = (
    Sample(
        id="legacy-flask-api",
        name="Legacy Flask API",
        filename="requirements.txt",
        description=(
            "Pinned 2021 Flask stack (Flask, Jinja2, requests, urllib3, PyYAML) "
            "with several known CVEs to upgrade."
        ),
        content=_LEGACY_FLASK_API,
    ),
    Sample(
        id="async-microservices",
        name="Async microservices",
        filename="requirements.txt",
        description=(
            "Async worker stack (httpx, aiohttp, celery, pydantic 1.x, "
            "SQLAlchemy 1.4) plus one unpinned range specifier."
        ),
        content=_ASYNC_MICROSERVICES,
    ),
    Sample(
        id="modern-fastapi-app",
        name="Modern FastAPI app",
        filename="pyproject.toml",
        description=(
            "PEP 621 pyproject.toml for a FastAPI service (FastAPI 0.95, "
            "Pydantic 1.10, Starlette 0.27) with a version range dependency."
        ),
        content=_MODERN_FASTAPI_APP,
    ),
)


__all__ = ["SAMPLES", "Sample"]

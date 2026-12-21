"""DepGuard HTTP API (FastAPI transport layer).

``create_app`` builds an app with an injectable AnalyzeService and container
factory; ``depguard.api.main:app`` is the module-level ASGI app for uvicorn.
"""

from __future__ import annotations

from depguard.api.main import app, create_app

__all__ = ["app", "create_app"]

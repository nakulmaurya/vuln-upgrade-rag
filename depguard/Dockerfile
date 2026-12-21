# syntax=docker/dockerfile:1.7
#
# DepGuard — CPU-only FastAPI + ONNX service for Google Cloud Run (2 vCPU / 2 GB).
#
# The build context is the `depguard/` package directory itself, so every path
# below is relative to `depguard/` and the package lands at /app/depguard:
#
#   docker build -t depguard ./depguard
#   docker run --rm -p 8080:8080 \
#     -e REDIS_URL=redis://host:6379/0 \
#     -e QDRANT_URL=http://host:6333 \
#     -e QDRANT_COLLECTION=changelogs \
#     depguard
#
# Secrets (GROQ_API_KEY / OPENROUTER_API_KEY) are injected at runtime only —
# never baked into a layer.

# ---------------------------------------------------------------------------
# Stage 1 — builder: resolve runtime deps into a venv, then fetch the two
# ONNX models. `depguard/models/` is .gitignore'd and .dockerignore'd, so the
# weights must be downloaded here; a failed download fails the build (we never
# ship an image that would raise ModelNotExported at request time).
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /build

# Dedicated venv, copied verbatim to the runtime stage under the same path
# (/opt/venv) so the interpreter shebangs inside bin/ stay valid.
RUN python -m venv /opt/venv

# Runtime dependencies only. Copied before any app code so editing source does
# not invalidate this (slow) install layer.
COPY requirements.txt ./requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# huggingface_hub is a build-time tool only: install it into the *system*
# interpreter, not /opt/venv, so it never bloats the runtime image.
RUN pip install --no-cache-dir huggingface_hub

# The Xenova mirrors ship ready-made ONNX exports (no torch/optimum needed).
# hf_hub_download returns a cache path, so copy each file into the layout the
# app expects: /models/<model>/model.onnx + /models/<model>/tokenizer.json.
RUN python - <<'PY'
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS = {
    "bge-small-en-v1.5": "Xenova/bge-small-en-v1.5",
    "ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
}

for local_name, repo_id in MODELS.items():
    target = Path("/models") / local_name
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(repo_id, "onnx/model.onnx"), target / "model.onnx")
    shutil.copyfile(hf_hub_download(repo_id, "tokenizer.json"), target / "tokenizer.json")
    print(f"fetched {repo_id} -> {target}")
PY

# Hard gate: an incomplete model directory must stop the build here, not at
# the first /v1/analyze request in production.
RUN test -s /models/bge-small-en-v1.5/model.onnx \
 && test -s /models/bge-small-en-v1.5/tokenizer.json \
 && test -s /models/ms-marco-MiniLM-L-6-v2/model.onnx \
 && test -s /models/ms-marco-MiniLM-L-6-v2/tokenizer.json

# ---------------------------------------------------------------------------
# Stage 2 — runtime: slim image, non-root user, app + venv + models only.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# onnxruntime's CPU wheel links against libgomp (OpenMP), which python:slim
# does not ship. Without it the ONNX sessions fail to import at startup.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PORT=8080

# Non-root runtime user. Cloud Run already sandboxes the container, but this
# keeps a local `docker run` equally safe and works with restrictive policies.
RUN groupadd --gid 10001 appuser \
 && useradd --uid 10001 --gid appuser --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

# Same absolute path as in the builder, so venv shebangs keep resolving.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# `COPY . /app/depguard` (not /app) so the package is importable as `depguard`
# and `uvicorn depguard.api.main:app` resolves.
COPY --chown=appuser:appuser . /app/depguard

# Models sit next to the package: embedder.py / onnx_reranker.py compute
# Path(__file__).resolve().parent.parent / "models" => /app/depguard/models.
COPY --from=builder --chown=appuser:appuser /models /app/depguard/models

USER appuser

EXPOSE 8080

# Shell form so Cloud Run's injected $PORT is expanded at container start;
# `exec` replaces the shell with uvicorn so it is PID 1 and receives SIGTERM
# for a graceful shutdown. --proxy-headers / --forwarded-allow-ips trust the
# Cloud Run front end (the only thing that can reach the container).
#
# A single worker is deliberate: every extra worker would load its own copy of
# both ONNX sessions (hundreds of MB RSS) plus its own LRU caches, which does
# not fit in 2 GB. Concurrency comes from asyncio plus the bounded semaphores
# in osv_client/onnx_reranker, sized for 2 vCPU and the 25-user k6 target.
CMD exec uvicorn depguard.api.main:app --host 0.0.0.0 --port "${PORT}" --workers 1 --proxy-headers --forwarded-allow-ips="*"

# Product & System Design Document: DepGuard (Python Dependency, CVE & Breaking-Change Upgrade Copilot)

**Status:** Final v1.0

**Target Launch:** December 26, 2026 (18-Day Sprint)

**Target Runtime:** Dockerized FastAPI on Google Cloud Run (2 vCPU, 2 GB RAM, CPU-only)

---

## 1. Problem Statement & Scope

Automated tools like Dependabot flag vulnerable packages and open version-bump PRs, but they do not tell engineers *what will actually break* between `current_version` and `target_version`. Engineers waste hours manually reading GitHub release notes across major/minor jumps.

**DepGuard** takes a Python dependency manifest (`requirements.txt` or `pyproject.toml`), deterministically identifies CVEs via OSV, computes the minimal safe upgrade target, and runs **version-bounded hybrid retrieval** over curated GitHub changelogs to return cited breaking changes—or explicitly abstains when no breaking-change evidence exists.

### Hard Non-Goals (Banned from v1)

* **No authentication, user accounts, or multi-tenant billing.** Zero-login public demo only.
* **No orchestration frameworks.** LangChain, LlamaIndex, and CrewAI are banned. Use raw `httpx`, `pydantic`, and explicit Python interfaces.
* **No non-Python ecosystems.** PyPI only.
* **No real-time GitHub scraping on user requests.** Changelogs for 40 high-traffic Python packages are pre-indexed offline; unknown packages still get deterministic OSV CVE checks and gracefully return `changelog_coverage: "unindexed"`.

---

## 2. Architecture & Module Boundaries

To prevent a tangled codebase, enforce strict **Hexagonal (Ports & Adapters)** separation from commit #1. `core/` must have **zero I/O imports** (no `httpx`, `redis`, `qdrant_client`, or `os.environ`).

```text
depguard/
├── core/                   # Pure business logic & domain models (100% unit-testable, zero I/O)
│   ├── models.py           # Pydantic contracts (Dependency, Vuln, Chunk, Report, Telemetry)
│   ├── parser.py           # requirements.txt & pyproject.toml -> pinned (pkg, semver) tuples
│   ├── semver_ops.py       # Version comparison, range bounds, minimal safe target calculation
│   ├── fusion.py           # Reciprocal Rank Fusion (RRF) & abstention threshold logic
│   └── ports.py            # Abstract Protocol classes for OSV, Cache, Retriever, Reranker, LLM
├── adapters/               # External I/O implementations
│   ├── osv_client.py       # Async OSV batch client + pagination + retry/backoff
│   ├── redis_cache.py      # Cache-aside for OSV records & semantic query responses
│   ├── search_store.py     # Qdrant (hybrid BM25/sparse + dense) with strict semver pre-filters
│   ├── onnx_reranker.py    # Quantized CPU cross-encoder (ONNX Runtime)
│   └── llm_router.py       # Primary LLM (Groq/Gemini) + circuit breaker + fallback provider
├── ingestion/              # Offline CLI pipeline
│   ├── fetch_releases.py   # GitHub Releases API fetcher for 40 curated packages
│   └── indexer.py          # Markdown chunking, semver metadata tagging, idempotent upserts
├── api/                    # FastAPI transport layer
│   ├── main.py             # App lifecycle, dependency injection, OpenTelemetry/JSON logging
│   └── routes.py           # POST /v1/analyze, GET /v1/health, GET /v1/samples
├── evals/                  # CI-gated evaluation harness
│   ├── golden_set.json     # 50 real upgrade scenarios with expected chunk IDs & abstention flags
│   └── run_evals.py        # Computes Recall@5, Citation Accuracy, Abstention Rate
└── loadtest/
    └── k6_script.js        # Concurrency & latency stress test

```

### End-to-End Request Flow (`POST /v1/analyze`)

1. **Parse:** `core/parser.py` extracts `(package, current_version)` tuples, stripping comments, hashes, and unpinned specifiers (flagging unpinned packages as warnings).
2. **Vulnerability Lookup:** `adapters/osv_client.py` sends a single `POST /v1/querybatch` request. For each returned `(id, modified)` pair, it checks Redis (`osv:{id}:{modified}`). Only cache misses trigger `GET /v1/vulns/{id}` (bounded by `asyncio.Semaphore(10)`).
3. **Target Calculation:** `core/semver_ops.py` computes the minimal `target_version` that resolves all active CVEs for each vulnerable package.
4. **Version-Bounded Hybrid Retrieval:** For each package requiring an upgrade (that exists in the 40-package index), `adapters/search_store.py` executes BM25 + dense vector search **pre-filtered** to `package == X AND current_version < release_version <= target_version`.
5. **Fusion & Rerank:** `core/fusion.py` merges results via RRF; `adapters/onnx_reranker.py` scores the top 20 chunks on CPU and keeps the top 5.
6. **Abstention Gate:** If zero chunks pass the version filter or the top reranker score is below `0.35`, the pipeline skips the LLM and emits a deterministic `status: "ABSTAINED_NO_EVIDENCE"` result.
7. **Bounded Synthesis:** `adapters/llm_router.py` generates a structured JSON summary of breaking changes where every claim must reference an exact `chunk_id` from step 5. Post-generation validation strips or flags any hallucinated `chunk_id`.
8. **Response + Telemetry:** Returns the `UpgradeReport` alongside per-stage millisecond timings and token cost.

---

## 3. Production Tech Stack

| Layer | Choice | Engineering Rationale |
| --- | --- | --- |
| **API & Concurrency** | FastAPI + `asyncio` + `httpx` | Native async I/O; strict request validation via Pydantic v2. |
| **Caching** | Redis (Upstash free tier or local Docker) | Cache-aside for OSV vulns and repeat manifest analyses; sub-5ms reads. |
| **Hybrid Search** | Qdrant (local/Cloud free tier) | Native support for dense + sparse (BM25/SPLADE) vectors and strict numeric payload pre-filtering in one engine. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (ONNX CPU) | Fast, 384-dim, runs cleanly on CPU without GPU costs. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (quantized ONNX) | ~20–40ms on CPU for 20 candidates; massive precision gain over raw vector search. |
| **LLM Synthesis** | Groq (`llama-4-scout` / `llama-3.3-70b`) + Gemini Flash fallback | Fast TTFT, cheap/free tier, forces you to build a real provider fallback circuit breaker. |
| **Observability** | `structlog` (JSON logs) + custom stage timer middleware | Correlation IDs per request; exposes p50/p95/p99 latency breakdown directly in the UI. |
| **Frontend** | Minimal single-page HTML/JS (or Next.js static export) | Paste/upload manifest, 3 pre-loaded sample files, collapsible telemetry drawer. |

---

## 4. Core Data Contracts

Define these in `core/models.py` before writing any adapter code:

```python
from pydantic import BaseModel, Field
from typing import Literal

class DependencySpec(BaseModel):
    name: str
    current_version: str
    is_pinned: bool

class BreakingChangeCitation(BaseModel):
    summary: str
    chunk_id: str
    release_version: str
    source_url: str
    severity: Literal["breaking", "deprecation", "behavior_change"]

class PackageUpgradePlan(BaseModel):
    package: str
    current_version: str
    target_version: str | None
    cve_ids: list[str]
    status: Literal["UPGRADE_REQUIRED", "SAFE", "ABSTAINED_NO_EVIDENCE", "UNINDEXED_CHANGELOG"]
    breaking_changes: list[BreakingChangeCitation] = Field(default_factory=list)

class StageTelemetry(BaseModel):
    request_id: str
    osv_ms: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    cache_hits: int
    estimated_cost_usd: float

class UpgradeReport(BaseModel):
    packages: list[PackageUpgradePlan]
    telemetry: StageTelemetry

```

---

## 5. Critical Engineering Details

### OSV Batching & Resilience

* `POST /v1/querybatch` returns minimal objects (`id`, `modified`) in the exact order of the input queries, plus an optional `next_page_token` per query.
* **Pagination:** Loop until all `next_page_token` fields are exhausted.
* **Retries:** Wrap all upstream HTTP calls (`OSV`, `GitHub`, `LLM`) with exponential backoff + jitter on `429` and `5xx` only. Never retry `400`/`404`.

### Semver Pre-Filtering Schema

Vector databases cannot natively compare semver strings like `"2.10.0" > "2.2.0"`. During offline ingestion, encode each release version into a monotonic integer:
`version_int = major * 1_000_000 + minor * 1_000 + patch`
Store `package` (keyword) and `version_int` (integer) as indexed payload fields in Qdrant. Every query strictly pre-filters `version_int > current_int AND version_int <= target_int`.

### Curated Corpus (40 Packages)

Index GitHub releases for the top 40 Python backend/ML packages (e.g., `fastapi`, `pydantic`, `django`, `flask`, `sqlalchemy`, `requests`, `httpx`, `urllib3`, `numpy`, `pandas`, `scikit-learn`, `pytest`, `celery`, `redis`, `cryptography`, `pyjwt`, `uvicorn`, `gunicorn`, `aiohttp`, `boto3`, etc.). Chunk by Markdown heading (`## Breaking Changes`, `## Deprecations`, etc.) with max 400 tokens per chunk and deterministic `chunk_id = sha256(f"{pkg}:{ver}:{heading}:{idx}")[:16]`.

---

## 6. Non-Functional Requirements & Eval Gates

### Latency & Concurrency Targets (2 vCPU Cloud Run)

* **OSV + Cache Lookup:** < 150ms p95 (cache warm), < 600ms p95 (cache cold).
* **Hybrid Retrieval + ONNX Rerank:** < 120ms p95 per upgraded package.
* **Concurrency Ceiling:** Must sustain **25 concurrent users** in `k6` with **0% 5xx errors** and **0 OOM kills** (enforced via `asyncio.Semaphore` on outbound HTTP and ONNX inference).

### CI-Gated Evaluation Harness (`evals/run_evals.py`)

Build a 50-case golden dataset covering:

* 30 real major/minor upgrades with known breaking changes (e.g., Pydantic v1 -> v2, SQLAlchemy 1.4 -> 2.0, FastAPI 0.95 -> 0.115).
* 20 "clean" or unanswerable upgrades where no breaking changes exist (testing abstention).

**CI Merge Gates:**

* **Retrieval Recall@5:** >= 0.85
* **Citation Validity Rate:** 100% (every returned `chunk_id` must exist in the retrieved context)
* **Abstention Precision:** >= 0.90 on clean/unanswerable upgrades

---

## 7. 18-Day Execution Schedule (Dec 8 – Dec 26)

| Dates | Phase | Hard Deliverables |
| --- | --- | --- |
| **Dec 8 – Dec 10** | **Foundation & OSV** | Repo skeleton, `core/models.py`, `core/parser.py`, `core/semver_ops.py`, `adapters/osv_client.py` + Redis cache-aside, unit tests passing. |
| **Dec 11 – Dec 13** | **Offline Ingestion** | `ingestion/fetch_releases.py` + `indexer.py` running against 40 packages; Qdrant populated with dense + sparse vectors and `version_int` metadata. |
| **Dec 14 – Dec 16** | **Hybrid RAG + ONNX** | `adapters/search_store.py`, `core/fusion.py`, `adapters/onnx_reranker.py`, abstention gate, and `adapters/llm_router.py` with fallback. |
| **Dec 17 – Dec 19** | **Eval Harness & CI** | 50-case `golden_set.json`, `run_evals.py` wired into GitHub Actions; tune chunking/RRF until Recall@5 >= 0.85. |
| **Dec 20 – Dec 22** | **API, UI & Telemetry** | FastAPI endpoints, `structlog` + stage timing middleware, minimal zero-login frontend with 3 sample manifests and live telemetry drawer. |
| **Dec 23 – Dec 26** | **Load Test & Launch** | Multi-stage Dockerfile, deploy to Google Cloud Run, run `k6` load test, publish p50/p95/p99 + eval table in README, record 60-second demo video. |

---

### Immediate Action (Today, Dec 8)

Create the repository, commit this `DESIGN.md`, and implement `core/models.py` and `core/parser.py` with unit tests for edge-case `requirements.txt` files (comments, git URLs, extras like `uvicorn[standard]==0.30.0`, unpinned packages). Paste your `parser.py` or `osv_client.py` here when ready for a strict code review.

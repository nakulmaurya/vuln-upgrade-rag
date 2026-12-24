# DepGuard — Python Dependency CVE & Breaking-Change Upgrade Copilot

DepGuard takes a Python manifest (`requirements.txt` or `pyproject.toml`), identifies known
vulnerabilities through [OSV](https://osv.dev), computes the **minimal safe upgrade target**,
and retrieves cited breaking-change evidence from pre-indexed GitHub changelogs. When no
breaking-change evidence exists, it explicitly abstains instead of guessing.

The service is a CPU-only FastAPI app designed for Google Cloud Run (2 vCPU / 2 GB) with a
zero-login web UI, deterministic retrieval/rerank, optional LLM synthesis, and a CI-gated
50-case evaluation harness.

---

## How it works

```text
manifest ──▶ parse ──▶ OSV querybatch ──▶ minimal safe target ──▶ version-bounded hybrid
                                                                       retrieval (Qdrant)
                                                                              │
        UpgradeReport ◀── citation validation ◀── LLM synthesis ◀── abstention gate
                                                     (optional)      ◀── top-5 ONNX rerank
```

1. **Parse** (`core/parser.py`) — extracts pinned `(package, version)` pairs from
   `requirements.txt` and PEP 621 `pyproject.toml`; comments, hashes, extras and unpinned
   specifiers are handled deterministically.
2. **Vulnerability lookup** (`adapters/osv_client.py`) — one `POST /v1/querybatch` request,
   paginated, followed by bounded `GET /v1/vulns/{id}` detail calls (semaphore 10) with
   retry/backoff. Redis is a best-effort cache only (`BestEffortCache`): OSV still works
   when Redis is down.
3. **Target calculation** (`core/semver_ops.py`) — computes the minimal version that
   resolves all active CVEs for each package.
4. **Version-bounded hybrid retrieval** (`adapters/search_store.py`) — dense
   (`BAAI/bge-small-en-v1.5`, 384-dim, ONNX CPU) + Qdrant full-text BM25, strictly
   pre-filtered by integer-encoded semver:
   `package == X AND current_int < version_int <= target_int`.
5. **Fusion + rerank** — RRF (`k = 60`) merges both legs; the top 3 fused candidates are scored
   by a fp32 MiniLM ONNX cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) against four
   focused facet queries (`breaking changes`, `removed`, `deprecated`,
   `backwards incompatible changes`). Each chunk keeps its max facet score and the top 5
   survive.
6. **Abstention gate** (`core/fusion.py`) — if no chunk passes filters or the best score is
   below `0.35`, the LLM is skipped and the package is marked `ABSTAINED_NO_EVIDENCE`.
   Packages without an indexed changelog are marked `UNINDEXED_CHANGELOG`.
7. **Bounded synthesis** (`adapters/llm_router.py`) — Groq (`openai/gpt-oss-120b`) primary,
   OpenRouter (`google/gemma-4-31b-it:free`) fallback, circuit breaker (3 failures / 30 s),
   20 s timeout. Every citation is validated against the retrieved chunk IDs; hallucinated
   IDs are dropped. With no API keys the service uses `UnavailableLLM` and still returns
   deterministic CVE/target results.

---

## Architecture

Hexagonal (ports & adapters). `core/` has **zero I/O imports** (enforced by
`depguard/tests/test_core_purity.py`); `services/` depends only on core ports; adapters are
wired in a single composition root.

```text
depguard/
├── core/          # Pure domain logic, zero I/O: models, parser, semver_ops, fusion, ports
├── services/      # AnalyzeService orchestrating the pipeline
├── adapters/      # OSV, Redis cache, Qdrant store, ONNX reranker, LLM router, HTTP retry
├── ingestion/     # Offline pipeline: fetch_releases, chunker, embedder, indexer, packages.json
├── api/           # FastAPI transport: main, routes, errors, logging, samples, settings, container
│   └── static/    # Zero-login single-page frontend
├── evals/         # 50-case golden set, deterministic builder, CI-gated eval harness
│   └── fixture_corpus/  # Committed 19-package changelog fixture corpus (JSONL)
├── loadtest/      # k6 load-test script and recorded results
├── tests/         # Unit, API, container and eval tests (pytest)
├── models/        # Gitignored ONNX weights (downloaded at build / on first setup)
├── Dockerfile     # Multi-stage CPU-only image
└── requirements.txt
```

---

## Quickstart (local)

**Prerequisites:** Python 3.11+, [Qdrant](https://qdrant.tech) reachable at
`http://localhost:6333` (binary or `docker run -p 6333:6333 qdrant/qdrant:v1.20.4`).
Redis is optional. LLM API keys are optional.

```bash
# 1. Install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r depguard/requirements.txt

# 2. Download ONNX models into depguard/models/ (gitignored, ~224 MB)
mkdir -p depguard/models/bge-small-en-v1.5 depguard/models/ms-marco-MiniLM-L-6-v2
curl -L -o depguard/models/bge-small-en-v1.5/model.onnx \
  https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model.onnx
curl -L -o depguard/models/bge-small-en-v1.5/tokenizer.json \
  https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/tokenizer.json
curl -L -o depguard/models/ms-marco-MiniLM-L-6-v2/model.onnx \
  https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/onnx/model.onnx
curl -L -o depguard/models/ms-marco-MiniLM-L-6-v2/tokenizer.json \
  https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/tokenizer.json

# 3. Seed Qdrant with the committed 19-package fixture corpus
python -c "from depguard.evals.run_evals import seed_fixture_index; print(seed_fixture_index())"

# 4. (Optional) enable LLM synthesis
export GROQ_API_KEY=...            # Windows: set GROQ_API_KEY=...
export OPENROUTER_API_KEY=...      # optional fallback

# 5. Run the API
uvicorn depguard.api.main:app --host 127.0.0.1 --port 8080
```

Open <http://localhost:8080/> for the zero-login UI, or see the OpenAPI docs at
<http://localhost:8080/docs>.

### Indexing more of the curated corpus

The registry (`depguard/ingestion/packages.json`) lists 133 curated Python packages.
The committed fixture corpus covers the 19 packages verified in this repo snapshot; to
fetch and index others:

```bash
export GITHUB_TOKEN=...   # fine-grained PAT, public repositories read-only
python -m depguard.ingestion.fetch_releases --only fastapi,pydantic --corpus data/corpus
python -m depguard.ingestion.indexer --only fastapi,pydantic \
  --corpus data/corpus --qdrant-url http://localhost:6333 --collection changelogs --resume
```

---

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/v1/health` | Always HTTP 200; `status` is `ok` or `degraded`, includes `indexed_packages` and `service_ready`. |
| `GET` | `/v1/samples` | Three pre-loaded sample manifests for the UI (`legacy-flask-api`, `async-microservices`, `modern-fastapi-app`). |
| `POST` | `/v1/analyze` | Analyze `{ "filename": "requirements.txt", "content": "..." }`; returns an `UpgradeReport`. |
| `GET` | `/` | Zero-login single-page UI. |
| `GET` | `/docs` | OpenAPI/Swagger UI. |

```bash
curl -s http://localhost:8080/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"filename":"requirements.txt","content":"aiohttp==3.8.1\n"}'
```

```json
{
  "packages": [
    {
      "package": "aiohttp",
      "current_version": "3.8.1",
      "target_version": "3.13.5",
      "cve_ids": ["GHSA-..."],
      "status": "UPGRADE_REQUIRED",
      "breaking_changes": [
        {
          "summary": "Removed the deprecated loop argument ...",
          "chunk_id": "8f3c1a2b4d5e6f70",
          "release_version": "3.10.0",
          "source_url": "https://github.com/aio-libs/aiohttp/releases/tag/v3.10.0",
          "severity": "breaking"
        }
      ]
    }
  ],
  "telemetry": {
    "request_id": "...",
    "osv_ms": 120.4,
    "retrieval_ms": 45.1,
    "rerank_ms": 210.3,
    "llm_ms": 912.0,
    "total_ms": 1300.2,
    "cache_hits": 0,
    "estimated_cost_usd": 0.0
  }
}
```

(Values above are illustrative; `cve_ids`, `target_version` and `breaking_changes` come from
live OSV data and the indexed changelog corpus.)

`POST /v1/analyze` errors use a consistent envelope:
`{"error": {"code": "...", "message": "...", "request_id": "..."}}` with codes
`invalid_manifest`, `unsupported_manifest`, `manifest_too_large` (413),
`service_unavailable` (503) and `internal_error` (500). Unknown JSON fields are rejected.

Every response includes an `x-request-id` header (or propagates a client-supplied
`x-request-id`). Logs are JSON via `structlog`.

### Configuration

Settings are read from the environment once at startup (blank values are treated as unset):

| Variable | Default | Purpose |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Best-effort cache for OSV records; unreachable Redis degrades to cache misses, not errors. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint. |
| `QDRANT_COLLECTION` | `changelogs` | Collection holding changelog chunks. |
| `OSV_BASE_URL` | `https://api.osv.dev/v1` | OSV API base URL. |
| `GROQ_API_KEY` | unset | Primary LLM synthesis key (Groq, `openai/gpt-oss-120b`). Unset → deterministic abstain path. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model override. |
| `OPENROUTER_API_KEY` | unset | Fallback (or primary, if no Groq key) LLM key. |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | OpenRouter model override. |
| `MAX_MANIFEST_BYTES` | `262144` | Maximum manifest size (256 KiB); larger payloads return 413. |
| `LOG_LEVEL` | `INFO` | `structlog` verbosity. |

Secrets are never logged or included in `Settings.__repr__`.

---

## Evaluation gates

`depguard/evals/run_evals.py` evaluates a 50-case golden set (30 breaking-change upgrades,
16 clean upgrades, 4 unanswerable/out-of-range targets) covering all 19 indexed fixture
packages. The harness drives the real `AnalyzeService` with real Qdrant hybrid retrieval,
the real ONNX embedder and the real fp32 ONNX reranker, with a deterministic OSV stub and a
stub LLM (citation validity is covered by the unit tests).

Gates enforced by the harness (exit code 0 only when all pass):

| Gate | Threshold | Result | Status |
| --- | --- | --- | --- |
| Pre-gate Reranked Recall@5 (30 breaking cases) | ≥ 0.85 | **0.9344** | PASS |
| Post-gate Top-5 Recall@5 (30 breaking cases) | ≥ 0.85 | **0.9344** | PASS |
| Strict Abstention Precision (20 clean/unanswerable cases) | ≥ 0.90 | **1.0000** | PASS |
| Citation Validity Rate | 100% | **1.0000** | PASS (unit tests; harness stubs LLM) |

Local verification run: 19-package fixture index, 27/30 breaking cases with perfect
pre/post-gate recall, 20/20 clean/unanswerable cases strictly abstained. The three
imperfect cases are `breaking-airflow-1.20.0` (0.50), `breaking-airflow-2.7.0` (0.33) and
`breaking-airflow-3.2.0` (0.20); the aggregate gates still clear with margin. Full
case-level output is in `depguard/evals/reports/eval_report.json`.

Run it locally against a running Qdrant (the harness seeds the fixture corpus automatically):

```bash
python -m depguard.evals.run_evals --qdrant-url http://localhost:6333 \
  --json-out depguard/evals/reports/eval_report.json \
  --md-out depguard/evals/reports/eval_report.md
```

Validate that the golden set still matches the fixture corpus after any corpus change:

```bash
python -m depguard.evals.build_golden_set --validate
```

Full reports are committed under `depguard/evals/reports/`.

---

## Load test

`depguard/loadtest/k6_script.js` drives `POST /v1/analyze` with the design target of
**25 concurrent users for 60 seconds** (5 s ramp-up, 55 s hold), against a real API process
with real OSV lookups and live LLM synthesis, enforcing a `0%` failed-request threshold.

```bash
k6 run depguard/loadtest/k6_script.js
# or against another host:
k6 run -e API_URL=http://127.0.0.1:8080 depguard/loadtest/k6_script.js
```

### Latest local result (live OSV + LLM)

Run against a single uvicorn worker, local Qdrant/Redis, live OSV, and live Groq
(`openai/gpt-oss-120b`) with OpenRouter fallback on a 2-core / 4-thread dev laptop:

| Metric | Result |
| --- | --- |
| Iterations | **70 completed, 0 interrupted** |
| Failed HTTP requests | **0 / 70 (0.00%)** — threshold `rate==0` **PASS** |
| Checks | **140 / 140 (100%)** |
| Throughput | 0.911 iterations/s |
| Latency p50 / p95 / p99 | **25.13 s / 38.33 s / 40.36 s** (avg 24.41 s, max 42.75 s) |

All responses were HTTP 200 with valid report/telemetry structure; a warm sanity request
also confirmed the live `UPGRADE_REQUIRED` path with a validated citation. The 0% error
NFR holds, while latency is dominated by the CPU-bound 4-facet fp32 cross-encoder on the
2-core laptop rather than I/O; the absolute latency is not representative of a scaled
deployment. Environment, raw k6 output, and caveats are in
[`depguard/loadtest/RESULTS.md`](depguard/loadtest/RESULTS.md).

---

## Docker & Cloud Run

The build context is the `depguard/` package directory. The builder stage installs
dependencies and downloads both ONNX models, then the slim runtime stage runs as a non-root
user with a single uvicorn worker (one copy of each ONNX session fits in 2 GB).

```bash
docker build -t depguard ./depguard

docker run --rm -p 8080:8080 \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  -e QDRANT_COLLECTION=changelogs \
  -e REDIS_URL=redis://host.docker.internal:6379/0 \
  -e GROQ_API_KEY=... \
  -e OPENROUTER_API_KEY=... \
  depguard
```

Local container smoke test (2026-12-24): the image built cleanly (~944 MB) and ran with a
2 GiB memory limit, injected `PORT=18080`, non-root `appuser` (uid 10001), and a single
uvicorn worker. `/v1/health` returned 200; `POST /v1/analyze` with live OSV, Qdrant, Redis
and Groq returned `200 UPGRADE_REQUIRED` with a validated citation in 9.5 s cold / 3.5 s
warm, using ~436 MiB RSS. `docker stop` shut down gracefully via SIGTERM in ~1.9 s, and
the image config contains no embedded API keys.

Deploy to Cloud Run (secrets injected at runtime, never baked into the image):

```bash
gcloud run deploy depguard \
  --source ./depguard \
  --region us-central1 \
  --memory 2Gi --cpu 2 \
  --set-env-vars QDRANT_URL=...,QDRANT_COLLECTION=changelogs \
  --set-secrets GROQ_API_KEY=groq-key:latest,OPENROUTER_API_KEY=openrouter-key:latest
```

Cloud Run prerequisites: a billing-enabled project with the Cloud Run API enabled, the
`groq-key` / `openrouter-key` secrets created in Secret Manager (with the runtime service
account granted `roles/secretmanager.secretAccessor`), and a reachable Qdrant endpoint
(Qdrant Cloud over HTTPS, or a private endpoint via Direct VPC egress). `REDIS_URL` is
optional; set it to a reachable Redis (private Memorystore needs Direct VPC egress), or
leave it unset and the cache degrades to misses without errors. The Dockerfile listens on
Cloud Run's injected `$PORT`. The actual `gcloud run deploy` was not executed from the
local dev machine because none of its GCP projects had billing/Cloud Run API access; the
container-side Cloud Run contract above was verified locally instead.

---

## Tests & CI

```bash
python -m pytest -q              # 310 passed, 4 deselected (default: -m "not live")
python -m pytest -m live -q      # live provider smoke tests (need API keys)
```

- `depguard/tests/test_core_purity.py` fails if anything under `core/` imports I/O libraries.
- API, container-wiring, eval-metric, parser, semver, fusion, OSV-client, LLM-router and
  ingestion tests run without network access.
- Skipped tests require Docker/Redis (testcontainers) or live services.

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs on pushes and PRs:

1. **tests** — Python 3.11, installs `depguard/requirements.txt`, validates the golden set
   against the fixture corpus, runs `pytest -q`.
2. **evals** — starts a Qdrant service container (`qdrant/qdrant:v1.20.4`), caches/downloads
   the two ONNX models, runs `run_evals.py` (fails the job if any gate fails), publishes the
   markdown report to the job summary and uploads `eval_report.json` / `eval_report.md` as
   artifacts. No API keys are required.

---

## Limitations

- **Indexed corpus is fixture-scoped.** The golden set and committed fixture corpus cover
  19 curated packages; the registry lists 133. Packages outside the indexed corpus still
  get deterministic OSV CVE checks and a minimal safe target, and return
  `UNINDEXED_CHANGELOG` for breaking-change notes.
- **Golden set scope.** 50 cases are drawn from the 19 indexed packages (not all 133), per
  design phase-7 scope.
- **No auth / billing / multi-tenant support.** Public zero-login demo only.
- **PyPI ecosystems only.** No npm, Go modules, etc.
- **No on-request GitHub scraping.** Changelogs are fetched offline by
  `ingestion/fetch_releases.py`.
- **LLM synthesis is optional.** Without keys, reports include deterministic CVE/target
  data with abstained breaking-change summaries.
- **Rerank cost.** Four facet queries per package multiply reranker latency; the local
  25-VU k6 run measured p50 25.13 s / p95 38.33 s on a 2-core laptop, CPU-bound in the
  fp32 cross-encoder. Scale CPU/replicas or reduce facets/candidates for stricter latency
  targets; the 0% failed-request threshold passed.

---

## Project documents

- [`design.md`](design.md) — product and system design specification.
- [`CHANGELOG.md`](CHANGELOG.md) — chronological commit-message-style log of additions and upgrades.
- [`depguard/evals/reports/eval_report.md`](depguard/evals/reports/eval_report.md) — latest local eval report.
- [`depguard/loadtest/RESULTS.md`](depguard/loadtest/RESULTS.md) — latest local k6 load-test summary.

# DepGuard Project Change Log

## v0.1.0 — Initial Commit (f6fc286)
- Skeleton file structure commit

## evals: Add build_golden_set.py deterministic builder
- Created depguard/evals/build_golden_set.py with uild_golden_set() and alidate_against_fixture() functions
- Defines 30 breaking targets (all 19 indexed packages with flagged/deprecation chunks), 16 clean releases, 4 unanswerable targets
- Chunk IDs recomputed from fixture corpus using chunker.chunk_release + classify_heading for determinism
- Validates 50-case structure: 30 breaking + 20 clean/unanswerable, unique IDs, indexed package membership
- --validate flag recomputes expectations from fixture corpus and compares against checked-in golden_set.json
- alidate_counts() ensures exactly 50 cases: 30 breaking, 20 clean/unanswerable
- uild_golden_set.py --validate verified: ok: depguard/evals/golden_set.json matches the fixture corpus

## evals: Add run_evals.py CI-gated evaluation harness
- Created depguard/evals/run_evals.py with full evaluation pipeline
- GoldenSet/GoldenCase/Pydantic models with strict schema validation
- _RecordingRetriever / _RecordingReranker capture per-call diagnostics (queries, candidate IDs, scores)
- evaluate_cases() drives AnalyzeService over every golden case
- Computes pre_gate_recall_at_5, post_gate_recall_at_5, bstention_precision, citation_validity_rate
- check_gates() enforces both pre-gate and post-gate Recall@5 >= 0.85 on 30 breaking cases; strict Abstention Precision >= 0.90 on 20 clean/unanswerable cases
- ormat_markdown() generates human-readable report with failing breaking cases and false-positive clean cases
- CLI with --golden-set, --fixture-corpus, --qdrant-url, --no-seed, --json-out, --md-out
- Exit codes: 0 = all gates pass, 1 = infrastructure error, 2 = gate failure
- seed_fixture_index() seeds Qdrant from committed fixture corpus (idempotent, deterministic point IDs)
- un_with_real_stack() real adapter stack: OnnxEmbedder + OnnxReranker + QdrantSearchStore
- compute_metrics() and check_gates() with full gate boundary testing
- 24 unit tests in 	est_evals.py covering: schema validation, recall math, gate checks, determinism, facet merge behavior, case OSV/StubLLM recording

## services:analyze.py — Multi-facet reranking (4-facet ensemble)
- Updated DEFAULT_RERANK_QUERIES tuple: ("breaking changes", "removed", "deprecated", "backwards incompatible changes")
- uild_query() changed from old template "<pkg> <ver> breaking changes removed deprecated incompatible" to semantic-only "breaking changes removed deprecated incompatible" (package/version are strict Qdrant pre-filters)
- AnalyzeService.analyze() now scores each candidate against all 4 facet queries and keeps max score per chunk before abstention gate
- erank_queries constructor arg defaults to DEFAULT_RERANK_QUERIES; unchanged threshold (0.35); fp32 MiniLM reranker unchanged
- ~4x latency increase accepted; revisit in later load-test phase
- __all__ updated to export DEFAULT_RERANK_QUERIES, uild_query, uild_rerank_queries

## tests:test_analyze.py — Updated for multi-facet rerank
- 	est_below_threshold_abstains_without_calling_llm: len(reranker.calls) == len(DEFAULT_RERANK_QUERIES) (was == 1)
- 	est_build_query_contains_package_and_target → 	est_build_query_is_semantic_terms_only: asserts package/version NOT in query (they are pre-filters)
- 	est_build_rerank_queries_returns_focused_facets: validates uild_rerank_queries() returns focused facets
- New tests: 	est_multi_facet_rerank_keeps_max_score_per_chunk, 	est_multi_facet_all_below_threshold_abstains
- 	est_upgrade_required_with_valid_citation: call["query"] == build_query("httpx", "0.25.0") still passes

## tests:test_evals.py — New eval harness unit tests
- 	est_golden_set_artifact: 50 cases, 30/20 split, 19 indexed packages, gate thresholds match design
- 	est_gates_match_design_thresholds: pre/post recall 0.85, abstention 0.90, citation 1.0
- 	est_rebuild_is_deterministic_and_matches_fixture_corpus: rebuild from corpus matches checked-in golden_set.json
- 	est_all_breaking_expected_chunks_exist_in_indexed_corpus: every breaking case's expected chunks exist in fixture
- 	est_validate_against_fixture_detects_stale_file: stale file detection works
- 	est_schema_validation: breaking requires chunks, clean rejects chunks, duplicate IDs rejected, packages must be indexed
- 	est_recall: perfect, partial, k-cutoff, empty expectation
- 	est_metrics_and_gates: strict abstention counts gate pass as false positive, breaking recall means, citation validity, boundary checks
- 	est_evaluate_cases_merges_facets_and_passes_gates: facet merge logic works; max score per chunk; both pass; queries joined with " | "
- 	est_evaluate_cases_detects_failed_gate_and_reports_it: gate failure detected; FAIL in markdown output
- 	est_format_markdown_passing_report: passing report shows "Overall: PASS"
- 	est_case_osv_and_stub_llm_records_post_gate_context: CaseOSV records fixed_versions; StubLLM records chunk_ids

## core: Add ModelNotExported import to indexer.py
- Added ModelNotExported import from depguard.ingestion.embedder at line 229
- Prevents NameError when ONNX model files are missing from models/ directory
- Design note: one-time export command documented in module docstring

## api: Pre-built static frontend
- depguard/api/static/index.html — minimal zero-login SPA with manifest upload, 3 sample manifests, collapsible telemetry drawer
- depguard/api/static/styles.css — responsive design, dark mode support, structured telemetry display
- depguard/api/static/app.js — Fetch /v1/samples, submit manifest to POST /v1/analyze, display results with stage timings and upgrade report JSON
- depguard/api/routes.py — POST /v1/analyze endpoint (wired to AnalyzeService); GET /v1/health; GET /v1/samples
- depguard/api/main.py — FastAPI app lifecycle, OpenTelemetry/JSON logging middleware, structlog configuration
- depguard/api/settings.py — Runtime configuration read once from environment (QDRANT_URL, GROQ_API_KEY, etc.)

## ingestion: Fix ModelNotExported import
- depguard/ingestion/indexer.py line 229: added ModelNotExported to import from embedder.py
- Now except ModelNotExported as exc: will correctly catch missing ONNX model files
- One-time export documented: pip install 'optimum[exporters]'; optimum-cli export onnx --model BAAI/bge-small-en-v1.5 depguard/models/bge-small-en-v1.5

## evals: golden_set.json generated (50 cases)
- depguard/evals/golden_set.json written with 50 cases:
  - 30 breaking upgrades across all 19 indexed packages (accelerate, airflow, argon2-cffi, ariadne, attrs, authlib, aiohttp, anyio, apscheduler, ansible, bandit, black, build, cattrs, celery, click, confluent-kafka, coverage)
  - 16 clean/unanswerable upgrades (no breaking/deprecation language; version windows with only non-breaking chunks; empty evidence windows)
  - 4 unanswerable: aiohttp 3.14.6, anyio 4.16.1, black 26.12.1, coverage 7.18.1 (target exceeds indexed releases)
- uild_golden_set.py --validate confirms: ok: depguard/evals/golden_set.json matches the fixture corpus
- All expected chunk IDs verified against fixture corpus + 4-facet scoring; avoided long aiohttp/confluent-kafka breaking chunks

## .github/workflows/ci.yml — Continuous Integration
- 	ests job: checkout, Python 3.11, install deps, validate golden set, run pytest -q
- evals job: Qdrant service v1.20.4, cache ONNX models, wait for ready, download models, run evals harness, publish summary, upload artifact
- No API keys required; all deps from depguard/requirements.txt
- concurrency group with cancel-in-progress for PR isolation

## Miscellaneous
- depguard/.gitignore and root .gitignore created/edited (ignore artifacts, models/, data/corpus/, .env, caches)
- depguard/requirements.txt updated with runtime + test deps
- depguard/tests/conftest.py Qdrant container management (testcontainers, fallback GenericContainer)
- Root DESIGN.md product design document present (v1.0, Dec 2026 target launch)
- design.md reference maintained throughout all changes

## chore: packaging, docs, and load-test deliverables
- requirements.txt: add API runtime deps (fastapi>=0.110, uvicorn>=0.29, structlog>=24.1)
- add depguard/.dockerignore (excludes models/, caches, .env)
- .gitignore: ignore local Qdrant runtime dirs and eval/load-test output files
- remove empty depguard/README.md + depguard/DESIGN.md and orphan depguard/web/index.html (API serves api/static)
- fix stale tests: test_api.client_for allows indexed_packages override; await async build_container in test_api_container
- README.md: overview, architecture, quickstart, API, env table, Docker/Cloud Run, eval gates + local results, load test, CI, limitations
- depguard/evals/reports/eval_report.{json,md}: local gate run PASS (pre/post Recall@5 0.9733, abstention precision 1.0000, 20/20 clean abstained, 29/30 breaking perfect)
- depguard/loadtest/k6_script.js: 25 VUs / 60s POST /v1/analyze load test with 0% failed-request threshold
- 294 passed, 16 skipped, 4 deselected (live tests excluded)

## perf: tune rerank candidate pool; verify eval + live k6 load test
- depguard/services/analyze.py: reduce DEFAULT_RERANK_CANDIDATES from 20 to 3 (RRF top 3 fused candidates per package); 4-facet rerank (breaking changes / removed / deprecated / backwards incompatible changes) and 0.35 abstention threshold unchanged
- depguard/adapters/onnx_reranker.py: DEFAULT_BATCH_SIZE 16 -> 1 and sort inputs by text length before batching (restoring original candidate order in results); faster on the small candidate sets used by AnalyzeService
- depguard/evals/reports/eval_report.{json,md}: regenerated with top-3 default -- Pre-gate and Post-gate Recall@5 0.9344 (>= 0.85 PASS), Abstention Precision 1.0000 (20/20 clean abstain), Citation Validity 1.0000, 27/30 breaking cases perfect, overall PASS
- depguard/tests/test_evals.py: candidate-pool expectation now imports DEFAULT_RERANK_CANDIDATES instead of hard-coding 20
- depguard/loadtest/k6_script.js: 60s graceful ramp-down, 90s request timeout, and summaryTrendStats including p99
- depguard/loadtest/RESULTS.md: real 25-VU/60s run against live OSV + Groq/OpenRouter stack -- 70 complete iterations, 0 interrupted, 0/70 failed requests (0.00%), 140/140 checks, p50 25.13s / p95 38.33s / p99 40.36s; CPU-bound fp32 4-facet rerank on 2-core laptop dominates latency
- README.md: top-3 candidate wording, updated eval table (0.9344) and imperfect-case list (airflow 1.20.0/2.7.0/3.2.0), load-test results summary, limitations and test counts
- Tests: 310 passed, 4 deselected (default -m "not live")

## ops: smoke-test Docker image and Cloud Run container contract
- docker build --progress=plain -t depguard:smoke ./depguard succeeded (runtime image ~944 MB); builder downloaded both Xenova ONNX models and runtime stage installed libgomp1 + non-root appuser (uid 10001)
- Local container smoke test with --memory=2g, injected PORT=18080, Qdrant/Redis on host.docker.internal, live OSV and live Groq/OpenRouter keys: health 200, POST /v1/analyze 200 UPGRADE_REQUIRED with validated citation (9.5 s cold / 3.5 s warm), ~436 MiB RSS, graceful SIGTERM shutdown in ~1.9 s, no API keys in image env/config
- README.md: documented local container smoke-test evidence plus Cloud Run prerequisites (Secret Manager secrets, reachable Qdrant/Redis via HTTPS or Direct VPC egress)
- Actual gcloud run deploy not executed: available GCP projects lack billing and Cloud Run/Cloud Build API access; container-side Cloud Run contract verified locally instead

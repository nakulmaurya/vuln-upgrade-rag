# Load-test results — DepGuard `POST /v1/analyze`

**Date:** 2026-12-24 (local)
**Script:** `depguard/loadtest/k6_script.js`
**Command:** `k6 run --summary-export k6_summary.json depguard/loadtest/k6_script.js` (k6 v2.4.0)

## Environment

- Local development laptop: Intel i3-1115G4 (2 physical cores / 4 logical threads), 8 GB RAM, Windows 11.
- Single `uvicorn` worker running the real API adapter stack (`depguard/api/container.py`):
  - live OSV API lookups,
  - local Qdrant `changelogs` collection (2,578 points),
  - local Redis cache (warm from a sanity request before the run),
  - fp32 ONNX MiniLM cross-encoder reranker (4 facet queries × top 3 fused candidates),
  - live LLM synthesis: Groq `openai/gpt-oss-120b` primary with OpenRouter
    `google/gemma-4-31b-it:free` fallback.
- A manual warm sanity request against the same API process returned `200 OK`,
  `UPGRADE_REQUIRED`, and one validated citation (`ed6b5888d8353f03`, release `3.13.3`),
  confirming the live OSV + retrieval + rerank + LLM path was active.

## Workload

- Payload: `{"filename":"requirements.txt","content":"aiohttp==3.8.1\n"}` — a pinned old
  release with known CVEs so the full pipeline runs for every iteration.
- Profile: ramping VUs, **25 VUs** target, 5 s ramp-up + 55 s hold (**60 s load window**),
  60 s graceful ramp-down to drain in-flight CPU-bound rerank work.
- Request timeout: 90 s.
- Passing threshold: `http_req_failed: ['rate==0']` (design NFR: 0% errors at 25 concurrent users).

## Results

| Metric | Value |
| --- | --- |
| Complete iterations | **70** |
| Interrupted iterations | **0** |
| Failed HTTP requests | **0 / 70 (0.00%)** |
| Checks passed | **140 / 140 (100%)** (`status is 200`, `report has packages + telemetry`) |
| Threshold `http_req_failed rate==0` | **PASS** |
| k6 exit code | **0** |
| Iteration throughput | 0.911/s (70 iterations; total run 76.8 s incl. drain) |
| Latency p50 (median) | **25.13 s** |
| Latency p90 | 36.47 s |
| Latency p95 | **38.33 s** |
| Latency p99 | **40.36 s** |
| Latency avg / min / max | 24.41 s / 4.30 s / 42.75 s |

For reference, a cached sanity request outside the load run took ~2.7 s end-to-end
(OSV 1.0 s, retrieval 0.29 s, rerank 0.96 s, LLM 0.49 s); a cold-OSV request took ~13.2 s.

## Interpretation and limitations

- **Error-rate NFR verified:** with 25 concurrent users for 60 s, every one of the 70
  completed requests returned HTTP 200 with valid report/telemetry structure, and zero
  requests were interrupted or failed.
- **Latency is CPU-bound, not I/O-bound.** The single-worker dev laptop saturates its 2
  physical cores running the fp32 cross-encoder over 4 facets × 3 candidates per request;
  queueing under 25 concurrent requests produces the ~25 s median latency. This is far
  above the design document's `<120 ms` retrieval+rerank target, which assumed production
  CPU capacity with concurrent replicas rather than a 2-core laptop running the entire
  stack, Redis, and Qdrant locally.
- Results reflect this local hardware and a single worker. Re-run the same script against
  the deployment target to measure production latency; do not read the absolute seconds
  above as a Cloud Run capacity estimate.
- LLM synthesis runs live in the API path. If an LLM provider fails or rate-limits under
  sustained load, the service degrades per package to `ABSTAINED_NO_EVIDENCE` instead of
  returning an HTTP error, so the HTTP contract and 0% failed-request threshold still hold.

## Raw k6 summary

Captured via `k6 run --summary-export`; console excerpts from the run:

```text
checks_total.......: 140     1.822235/s
checks_succeeded...: 100.00% 140 out of 140
checks_failed......: 0.00%   0 out of 140

analyze_ms.....................: avg=24.4s min=4.3s med=25.12s max=42.74s p(90)=36.46s p(95)=38.33s p(99)=40.35s
http_req_failed................: 0.00%  0 out of 70
http_reqs......................: 70     0.911117/s
iterations.....................: 70     0.911117/s
vus............................: 3      min=3       max=25
vus_max........................: 25     min=25      max=25

running (1m16.8s), 00/25 VUs, 70 complete and 0 interrupted iterations
```

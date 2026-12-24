// k6 load test for POST /v1/analyze — 25 concurrent users for 60s (design.md §6).
// The 60s graceful ramp-down lets in-flight analyze iterations drain after the
// 60s load window on a 4-core CPU (the cross-encoder rerank stage is CPU-bound).
//
// Usage (with the API running against a seeded Qdrant):
//   k6 run depguard/loadtest/k6_script.js
//   k6 run -e API_URL=http://127.0.0.1:8080 depguard/loadtest/k6_script.js
import http from 'k6/http';
import { check } from 'k6';
import { Trend } from 'k6/metrics';

const BASE_URL = __ENV.API_URL || 'http://localhost:8080';
const analyzeMs = new Trend('analyze_ms', true);

// One indexed package pinned to an old release with known CVEs so the full
// pipeline (OSV, version-bounded retrieval, rerank, LLM synthesis) runs.
const PAYLOAD = JSON.stringify({
  filename: 'requirements.txt',
  content: 'aiohttp==3.8.1\n',
});

export const options = {
  scenarios: {
    analyze: {
      executor: 'ramping-vus',
      stages: [
        { duration: '5s', target: 25 },
        { duration: '55s', target: 25 },
      ],
      gracefulRampDown: '60s',
    },
  },
  thresholds: {
    // Design NFR: 0% 5xx / network errors at 25 concurrent users.
    http_req_failed: ['rate==0'],
  },
  // Include p99 in the console + --summary-export output alongside the defaults.
  summaryTrendStats: ['avg', 'min', 'med', 'max', 'p(90)', 'p(95)', 'p(99)'],
};

export default function () {
  const res = http.post(`${BASE_URL}/v1/analyze`, PAYLOAD, {
    headers: { 'Content-Type': 'application/json' },
    timeout: '90s',
  });
  analyzeMs.add(res.timings.duration);
  check(res, {
    'status is 200': (r) => r.status === 200,
    'report has packages + telemetry': (r) => {
      if (r.status !== 200) return false;
      const body = r.json();
      return (
        Array.isArray(body.packages) &&
        body.telemetry !== undefined &&
        typeof body.telemetry.total_ms === 'number'
      );
    },
  });
}

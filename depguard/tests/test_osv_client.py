"""Unit tests for adapters/osv_client.py using httpx.MockTransport."""

import json

import httpx
import pytest

from depguard.adapters.osv_client import (
    DEGRADED_VULN_TTL_SECONDS,
    GOOD_VULN_TTL_SECONDS,
    OSVBatchError,
    OSVClient,
)
from depguard.core.models import DependencySpec, Vuln


async def noop_sleep(_seconds: float) -> None:
    pass


class MemoryCache:
    """In-memory CachePort double that records TTLs."""

    def __init__(self):
        self.store: dict[str, tuple[str, int]] = {}
        self.get_calls = 0

    async def get(self, key):
        self.get_calls += 1
        item = self.store.get(key)
        return None if item is None else item[0]

    async def set(self, key, value, ttl_seconds=3600):
        self.store[key] = (value, ttl_seconds)

    def ttl(self, key) -> int:
        return self.store[key][1]


class FakeOSV:
    """Scripted OSV.dev upstream: records every request, serves canned responses."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.bodies: list[dict] = []
        self.querybatch_responses: list[dict] = []
        self.querybatch_status: int = 200
        self.status_sequence: list[int] = []  # one-shot status codes for querybatch
        self.vuln_records: dict[str, dict] = {}
        self.vuln_status_sequence: list[int] = []  # one-shot codes for GET /vulns/{id}

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path))
        if request.content:
            self.bodies.append(json.loads(request.content))

        if request.method == "POST" and request.url.path.endswith("/querybatch"):
            if self.status_sequence:
                status = self.status_sequence.pop(0)
            else:
                status = self.querybatch_status
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json=self.querybatch_responses.pop(0))

        if request.method == "GET" and "/vulns/" in request.url.path:
            if self.vuln_status_sequence:
                status = self.vuln_status_sequence.pop(0)
                if status != 200:
                    return httpx.Response(status)
            vuln_id = request.url.path.rsplit("/", 1)[-1]
            record = self.vuln_records.get(vuln_id)
            if record is None:
                return httpx.Response(404)
            return httpx.Response(200, json=record)

        return httpx.Response(404)

    # helpers -------------------------------------------------------------
    def count(self, method: str, path_contains: str = "") -> int:
        return sum(
            1
            for m, p in self.calls
            if m == method and path_contains in p
        )


def dep(name: str, version: str, pinned: bool = True) -> DependencySpec:
    return DependencySpec(name=name, current_version=version, is_pinned=pinned)


def record(pkg: str, fixed: tuple[str, ...] = ("2.32.0",), summary: str = "Bad thing happens") -> dict:
    events = [{"introduced": "0"}] + [{"fixed": v} for v in fixed]
    return {
        "id": "x",
        "summary": summary,
        "affected": [
            {
                "package": {"ecosystem": "PyPI", "name": pkg},
                "ranges": [{"type": "ECOSYSTEM", "events": events}],
            }
        ],
    }


def make_osv(fake: FakeOSV, cache: MemoryCache | None = None, **kwargs) -> OSVClient:
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(fake), base_url="https://api.osv.dev/v1"
    )
    return OSVClient(cache or MemoryCache(), client=http, sleep=noop_sleep, **kwargs)


async def test_happy_path_fetches_and_caches():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "GHSA-1", "modified": "2024-01-01"}]}]}
    ]
    fake.vuln_records["GHSA-1"] = record("requests", fixed=("2.32.0",))

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert len(vulns) == 1
    v = vulns[0]
    assert (v.vuln_id, v.package, v.summary) == ("GHSA-1", "requests", "Bad thing happens")
    assert v.fixed_versions == ["2.32.0"]
    assert fake.count("POST", "/querybatch") == 1
    assert fake.count("GET", "/vulns/GHSA-1") == 1


async def test_good_parse_gets_long_ttl():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "GHSA-1", "modified": "2024-01-01"}]}]}
    ]
    fake.vuln_records["GHSA-1"] = record("requests", fixed=("2.32.0",))

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)
    await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert cache.ttl("osv:GHSA-1:2024-01-01") == GOOD_VULN_TTL_SECONDS


async def test_unpinned_dependencies_are_skipped():
    fake = FakeOSV()
    client = make_osv(fake)
    vulns = await client.get_vulnerabilities(
        [dep("requests", "", pinned=False), dep("django", "")]
    )
    assert vulns == []
    assert fake.calls == []  # no upstream traffic at all


async def test_l2_cache_hit_avoids_upstream_get():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "GHSA-1", "modified": "2024-01-01"}]}]}
    ]
    cache = MemoryCache()
    seeded = Vuln(vuln_id="GHSA-1", package="requests", fixed_versions=["2.32.0"])
    cache.store["osv:GHSA-1:2024-01-01"] = (seeded.model_dump_json(), 3600)

    client = make_osv(fake, cache=cache)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert fake.count("GET") == 0  # no upstream GET at all
    assert vulns == [seeded]


async def test_l1_hit_skips_even_redis():
    batch_response = {
        "results": [{"vulns": [{"id": "GHSA-1", "modified": "2024-01-01"}]}]
    }
    fake = FakeOSV()
    fake.querybatch_responses = [batch_response, batch_response]
    fake.vuln_records["GHSA-1"] = record("requests", fixed=("2.32.0",))

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)

    await client.get_vulnerabilities([dep("requests", "2.31.0")])
    gets_after_first = cache.get_calls
    assert fake.count("GET") == 1

    await client.get_vulnerabilities([dep("requests", "2.31.0")])
    assert cache.get_calls == gets_after_first  # L1 short-circuited Redis
    assert fake.count("GET") == 1  # and upstream


async def test_lru_eviction_respects_size_bound():
    batch_response = {
        "results": [
            {
                "vulns": [
                    {"id": "A", "modified": "m1"},
                    {"id": "B", "modified": "m2"},
                ]
            }
        ]
    }
    fake = FakeOSV()
    fake.querybatch_responses = [batch_response, batch_response]
    fake.vuln_records["A"] = record("requests", fixed=("1.0.1",))
    fake.vuln_records["B"] = record("requests", fixed=("1.0.2",))

    cache = MemoryCache()
    client = make_osv(fake, cache=cache, lru_size=1)

    await client.get_vulnerabilities([dep("requests", "1.0.0")])
    assert cache.get_calls == 2  # A and B both missed

    await client.get_vulnerabilities([dep("requests", "1.0.0")])
    # A was evicted by B (L1 size 1), then B evicted by A: both hit Redis,
    # but zero upstream GETs on the second run.
    assert cache.get_calls == 4
    assert fake.count("GET") == 2


async def test_pagination_merges_all_pages_in_order():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {
            "results": [
                {
                    "vulns": [{"id": "A", "modified": "m1"}],
                    "next_page_token": "tok-1",
                }
            ]
        },
        {"results": [{"vulns": [{"id": "B", "modified": "m2"}]}]},
    ]
    fake.vuln_records["A"] = record("requests", fixed=("2.31.1",))
    fake.vuln_records["B"] = record("requests", fixed=("2.31.2",))

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert fake.count("POST", "/querybatch") == 2
    # second batch request must carry the page token
    assert fake.bodies[1]["queries"][0]["page_token"] == "tok-1"
    assert [v.vuln_id for v in vulns] == ["A", "B"]


async def test_results_map_back_to_their_package():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {
            "results": [
                {"vulns": [{"id": "A", "modified": "m1"}]},
                {"vulns": [{"id": "B", "modified": "m2"}]},
            ]
        }
    ]
    fake.vuln_records["A"] = record("requests", fixed=("2.31.1",))
    fake.vuln_records["B"] = record("urllib3", fixed=("1.25.0",))

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities(
        [dep("requests", "2.31.0"), dep("urllib3", "1.24.0")]
    )

    by_id = {v.vuln_id: v for v in vulns}
    assert by_id["A"].package == "requests"
    assert by_id["B"].package == "urllib3"
    assert by_id["B"].fixed_versions == ["1.25.0"]


async def test_strict_batch_failure_raises():
    fake = FakeOSV()
    fake.querybatch_status = 500  # every querybatch call fails

    client = make_osv(fake)
    with pytest.raises(OSVBatchError, match="querybatch"):
        await client.get_vulnerabilities([dep("requests", "2.31.0")])
    assert fake.count("POST", "/querybatch") == 3  # default max_attempts


async def test_batch_retries_429_then_succeeds():
    fake = FakeOSV()
    fake.status_sequence = [429]
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "A", "modified": "m1"}]}]}
    ]
    fake.vuln_records["A"] = record("requests", fixed=("2.31.1",))

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])
    assert len(vulns) == 1
    assert fake.count("POST", "/querybatch") == 2  # one 429, then success


async def test_malformed_batch_response_raises():
    fake = FakeOSV()
    fake.querybatch_responses = [{"results": "not-a-list"}]

    client = make_osv(fake)
    with pytest.raises(OSVBatchError):
        await client.get_vulnerabilities([dep("requests", "2.31.0")])


async def test_vuln_get_404_yields_degraded_vuln():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "GHOST", "modified": "m1"}]}]}
    ]
    # no record for GHOST -> upstream GET returns 404

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert len(vulns) == 1  # the CVE is never silently dropped
    v = vulns[0]
    assert (v.vuln_id, v.package, v.fixed_versions) == ("GHOST", "requests", [])
    assert cache.ttl("osv:GHOST:m1") == DEGRADED_VULN_TTL_SECONDS


async def test_malformed_record_yields_degraded_vuln():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "BAD", "modified": "m1"}]}]}
    ]
    fake.vuln_records["BAD"] = {"id": "BAD", "affected": []}  # unusable structure

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert vulns[0].fixed_versions == []
    assert cache.ttl("osv:BAD:m1") == DEGRADED_VULN_TTL_SECONDS


async def test_unfixed_vuln_is_valid_not_degraded():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "NOFIX", "modified": "m1"}]}]}
    ]
    # introduced-only events: vulnerable, but no fix released yet — valid data
    fake.vuln_records["NOFIX"] = {
        "id": "NOFIX",
        "summary": "Unfixable for now",
        "affected": [
            {
                "package": {"ecosystem": "PyPI", "name": "requests"},
                "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}]}],
            }
        ],
    }

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert vulns[0].fixed_versions == []
    assert vulns[0].summary == "Unfixable for now"
    assert cache.ttl("osv:NOFIX:m1") == GOOD_VULN_TTL_SECONDS


async def test_non_pypi_affected_entries_are_ignored():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "MIX", "modified": "m1"}]}]}
    ]
    fake.vuln_records["MIX"] = {
        "id": "MIX",
        "summary": "Multi-ecosystem advisory",
        "affected": [
            {
                "package": {"ecosystem": "Go", "name": "requests"},
                "ranges": [{"type": "ECOSYSTEM", "events": [{"fixed": "9.9.9"}]}],
            },
            {
                "package": {"ecosystem": "PyPI", "name": "requests"},
                "ranges": [{"type": "ECOSYSTEM", "events": [{"fixed": "2.31.1"}]}],
            },
        ],
    }

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])
    assert vulns[0].fixed_versions == ["2.31.1"]  # Go's 9.9.9 not leaked in


async def test_degraded_entries_do_not_enter_l1():
    batch_response = {"results": [{"vulns": [{"id": "GHOST", "modified": "m1"}]}]}
    fake = FakeOSV()
    fake.querybatch_responses = [batch_response, batch_response]
    # no record for GHOST -> 404 -> degraded every time

    cache = MemoryCache()
    client = make_osv(fake, cache=cache)
    await client.get_vulnerabilities([dep("requests", "2.31.0")])
    await client.get_vulnerabilities([dep("requests", "2.31.0")])
    # Second run must consult Redis (proving GHOST is not in L1) so the
    # short degraded TTL stays in charge of self-healing.
    assert cache.get_calls == 2


async def test_corrupt_cache_entry_falls_through_to_fetch():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "A", "modified": "m1"}]}]}
    ]
    fake.vuln_records["A"] = record("requests", fixed=("2.31.1",))

    cache = MemoryCache()
    cache.store["osv:A:m1"] = ("{corrupt json", 3600)

    client = make_osv(fake, cache=cache)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])

    assert fake.count("GET", "/vulns/A") == 1  # fell through to upstream
    assert vulns[0].fixed_versions == ["2.31.1"]
    # cache was repaired with the fresh parse
    assert cache.store["osv:A:m1"][0] == vulns[0].model_dump_json()


async def test_vuln_get_retries_429_then_succeeds():
    fake = FakeOSV()
    fake.querybatch_responses = [
        {"results": [{"vulns": [{"id": "A", "modified": "m1"}]}]}
    ]
    fake.vuln_status_sequence = [429]
    fake.vuln_records["A"] = record("requests", fixed=("2.31.1",))

    client = make_osv(fake)
    vulns = await client.get_vulnerabilities([dep("requests", "2.31.0")])
    assert vulns[0].fixed_versions == ["2.31.1"]
    assert fake.count("GET", "/vulns/A") == 2  # one 429, then success


async def test_batch_chunking_splits_large_inputs():
    fake = FakeOSV()
    # one result per query, empty vulns for all
    fake.querybatch_responses = [
        {"results": [{"vulns": []}] * 3},
        {"results": [{"vulns": []}] * 2},
    ]

    client = make_osv(fake, batch_size=3)
    deps = [dep(f"pkg{i}", "1.0.0") for i in range(5)]
    vulns = await client.get_vulnerabilities(deps)

    assert vulns == []
    assert fake.count("POST", "/querybatch") == 2
    assert len(fake.bodies[0]["queries"]) == 3
    assert len(fake.bodies[1]["queries"]) == 2

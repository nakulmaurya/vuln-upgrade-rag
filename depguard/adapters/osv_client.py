"""Async OSV.dev client implementing the core OSVPort contract.

Pipeline (DESIGN.md, "OSV Batching & Resilience"):
- pinned dependencies are chunked (<= batch_size) into POST /v1/querybatch
- per-query ``next_page_token`` pagination loops until exhausted; results
  merge in input order
- two-tier cache-aside before any GET /v1/vulns/{id}:
    L1: in-process bounded LRU (instant lookup, bounded per-instance RAM)
    L2: injected CachePort, key ``osv:{id}:{modified}``
  Keys are immutable (``modified`` bumps on upstream updates), so trusted
  parses get a 24h TTL while degraded entries get a 5-minute TTL so bad
  data self-heals instead of being poisoned into the cache.
- upstream GETs run under an asyncio.Semaphore to bound concurrency

Failure policy (strict batch / soft GETs):
- querybatch exhausted retries  -> OSVBatchError; the request must fail.
  A security tool must never report "SAFE" based on a failed lookup.
- individual vuln GET failures (404, malformed record, exhausted retries)
  -> degraded Vuln{vuln_id, fixed_versions: []}: the CVE still surfaces
  (status: vulnerable, no known fix) and is never silently dropped.
  Degraded entries are cached briefly (5 min) but never enter L1, so they
  self-heal once upstream recovers.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import ValidationError

from depguard.adapters.http_retry import UpstreamRetryError, retry_request
from depguard.core.models import DependencySpec, Vuln
from depguard.core.parser import normalize_name
from depguard.core.ports import CachePort, OSVPort

DEFAULT_BASE_URL = "https://api.osv.dev/v1"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_CONCURRENCY = 10
DEFAULT_BATCH_SIZE = 1000
DEFAULT_LRU_SIZE = 512
GOOD_VULN_TTL_SECONDS = 24 * 60 * 60
DEGRADED_VULN_TTL_SECONDS = 5 * 60
PYPI_ECOSYSTEM = "PyPI"

SleepFn = Callable[[float], Awaitable[None]]


class OSVBatchError(RuntimeError):
    """querybatch failed permanently (retries exhausted or malformed response)."""


class OSVClient(OSVPort):
    """Async OSV.dev client with pagination, two-tier caching, bounded GETs."""

    def __init__(
        self,
        cache: CachePort,
        *,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        batch_size: int = DEFAULT_BATCH_SIZE,
        lru_size: int = DEFAULT_LRU_SIZE,
        good_vuln_ttl_seconds: int = GOOD_VULN_TTL_SECONDS,
        degraded_vuln_ttl_seconds: int = DEGRADED_VULN_TTL_SECONDS,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._cache = cache
        self._base_url = base_url.rstrip("/")
        self._client = (
            client if client is not None else httpx.AsyncClient(timeout=timeout_seconds)
        )
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._batch_size = max(1, batch_size)
        self._good_ttl = good_vuln_ttl_seconds
        self._degraded_ttl = degraded_vuln_ttl_seconds
        self._sleep = sleep
        self._lru: OrderedDict[str, Vuln] = OrderedDict()
        self._lru_size = max(1, lru_size)
        self._cache_hits = 0

    @property
    def cache_hits(self) -> int:
        """Cumulative L1 + L2 hits; the analyze service reads deltas per request."""
        return self._cache_hits

    async def aclose(self) -> None:
        """Close the underlying HTTP client if we own it."""
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------ OSVPort

    async def get_vulnerabilities(
        self, dependencies: list[DependencySpec]
    ) -> list[Vuln]:
        """Look up active CVEs for all pinned dependencies.

        Unpinned dependencies are skipped: OSV queries need an exact version
        and range specifiers cannot be checked deterministically.
        """
        pinned = [
            (normalize_name(dep.name), dep.current_version)
            for dep in dependencies
            if dep.is_pinned and dep.current_version
        ]
        if not pinned:
            return []

        vulns: list[Vuln] = []
        for start in range(0, len(pinned), self._batch_size):
            batch = pinned[start : start + self._batch_size]
            vulns.extend(await self._query_batch(batch))
        return vulns

    # ------------------------------------------------------------------ internals

    async def _query_batch(self, batch: list[tuple[str, str]]) -> list[Vuln]:
        """Query one batch, paginating per-query next_page_token until done."""
        tokens: list[str | None] = [None] * len(batch)
        refs: list[list[dict[str, Any]]] = [[] for _ in batch]
        pending = list(range(len(batch)))

        while pending:
            queries = []
            for idx in pending:
                query: dict[str, Any] = {
                    "package": {"name": batch[idx][0], "ecosystem": PYPI_ECOSYSTEM},
                    "version": batch[idx][1],
                }
                if tokens[idx] is not None:
                    query["page_token"] = tokens[idx]
                queries.append(query)

            data = await self._post_querybatch({"queries": queries})
            results = data.get("results")
            if not isinstance(results, list) or len(results) != len(pending):
                raise OSVBatchError(
                    f"querybatch returned {len(results) if isinstance(results, list) else 'malformed'} "
                    f"results for {len(pending)} queries"
                )

            still_pending: list[int] = []
            for pos, idx in enumerate(pending):
                result = results[pos]
                if not isinstance(result, dict):
                    raise OSVBatchError("querybatch returned a malformed result entry")
                raw_vulns = result.get("vulns") or []
                refs[idx].extend(
                    v for v in raw_vulns if isinstance(v, dict) and v.get("id")
                )
                token = result.get("next_page_token")
                if token:
                    tokens[idx] = str(token)
                    still_pending.append(idx)
                else:
                    tokens[idx] = None
            pending = still_pending

        tasks = [
            self._resolve_vuln(batch[idx][0], ref)
            for idx in range(len(batch))
            for ref in refs[idx]
        ]
        return list(await asyncio.gather(*tasks))

    async def _post_querybatch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST /querybatch with retries. Strict: any permanent failure raises."""
        try:
            response = await retry_request(
                lambda: self._client.post(f"{self._base_url}/querybatch", json=payload),
                sleep=self._sleep,
            )
            response.raise_for_status()
            data = response.json()
        except (UpstreamRetryError, httpx.HTTPStatusError, ValueError) as exc:
            raise OSVBatchError(f"OSV querybatch failed: {exc}") from exc
        if not isinstance(data, dict):
            raise OSVBatchError("OSV querybatch returned a non-object response")
        return data

    async def _resolve_vuln(self, package: str, ref: dict[str, Any]) -> Vuln:
        """Resolve one (id, modified) ref to a Vuln via L1 -> L2 -> upstream."""
        vuln_id = str(ref["id"])
        modified = str(ref.get("modified", ""))
        key = f"osv:{vuln_id}:{modified}"

        hit = self._lru_get(key)
        if hit is not None:
            self._cache_hits += 1
            return hit

        raw = await self._cache.get(key)
        if raw is not None:
            try:
                vuln = Vuln.model_validate_json(raw)
            except ValidationError:
                pass  # corrupt cache entry: fall through to a fresh fetch
            else:
                self._lru_put(key, vuln)
                self._cache_hits += 1
                return vuln

        record = await self._fetch_vuln_record(vuln_id)
        vuln, degraded = self._parse_vuln_record(package, vuln_id, record)
        ttl = self._degraded_ttl if degraded else self._good_ttl
        await self._cache.set(key, vuln.model_dump_json(), ttl_seconds=ttl)
        if not degraded:
            # Degraded entries must not stick in L1: the short L2 TTL is the
            # self-heal mechanism, so only trusted parses get instant lookup.
            self._lru_put(key, vuln)
        return vuln

    async def _fetch_vuln_record(self, vuln_id: str) -> dict[str, Any] | None:
        """GET /vulns/{id} under the concurrency semaphore. Soft: None on failure."""
        async with self._semaphore:
            try:
                response = await retry_request(
                    lambda: self._client.get(f"{self._base_url}/vulns/{vuln_id}"),
                    sleep=self._sleep,
                )
            except UpstreamRetryError:
                return None
        if response.status_code == 404:
            return None
        try:
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPStatusError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _parse_vuln_record(
        self, package: str, vuln_id: str, record: dict[str, Any] | None
    ) -> tuple[Vuln, bool]:
        """Extract a Vuln from a raw OSV record. The bool flag marks degraded parses.

        A record is trusted only when it contains a PyPI ``affected`` entry for
        our package with real range events. ``fixed_versions`` may then be
        legitimately empty (vulnerable with no fix released yet) — that is
        valid data and gets the long TTL. Anything unparseable is degraded:
        cached briefly so the CVE still surfaces but self-heals.
        """
        if not isinstance(record, dict):
            return self._degraded_vuln(package, vuln_id)
        affected = record.get("affected")
        if not isinstance(affected, list) or not affected:
            return self._degraded_vuln(package, vuln_id)

        saw_pypi_entry = False
        saw_range_events = False
        fixed: list[str] = []
        for entry in affected:
            if not isinstance(entry, dict):
                continue
            pkg = entry.get("package") or {}
            if not isinstance(pkg, dict) or pkg.get("ecosystem") != PYPI_ECOSYSTEM:
                continue
            if normalize_name(str(pkg.get("name", ""))) != package:
                continue
            saw_pypi_entry = True
            ranges = entry.get("ranges") or []
            if not isinstance(ranges, list):
                continue
            for rng in ranges:
                if not isinstance(rng, dict):
                    continue
                events = rng.get("events") or []
                if isinstance(events, list) and events:
                    saw_range_events = True
                    for event in events:
                        if isinstance(event, dict) and event.get("fixed"):
                            version = str(event["fixed"])
                            if version not in fixed:
                                fixed.append(version)

        if not saw_pypi_entry or not saw_range_events:
            return self._degraded_vuln(package, vuln_id)

        summary = str(record.get("summary") or record.get("details") or "")[:500]
        return (
            Vuln(
                vuln_id=vuln_id,
                package=package,
                summary=summary,
                fixed_versions=fixed,
            ),
            False,
        )

    def _degraded_vuln(self, package: str, vuln_id: str) -> tuple[Vuln, bool]:
        """Degraded Vuln: CVE visible, no trusted fix data."""
        vuln = Vuln(vuln_id=vuln_id, package=package, summary="", fixed_versions=[])
        return vuln, True

    def _lru_get(self, key: str) -> Vuln | None:
        if key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        return None

    def _lru_put(self, key: str, vuln: Vuln) -> None:
        self._lru[key] = vuln
        self._lru.move_to_end(key)
        while len(self._lru) > self._lru_size:
            self._lru.popitem(last=False)

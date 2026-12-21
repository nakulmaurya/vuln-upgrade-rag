"""GitHub Releases fetcher: paginated, token-authenticated, corpus writer.

CLI (from repo root):
    python -m depguard.ingestion.fetch_releases [--only fastapi,httpx]
        [--since 2021-01-01] [--force] [--corpus data/corpus]

Requires GITHUB_TOKEN (fine-grained PAT, "Public repositories (read-only)"
access — create one at https://github.com/settings/personal-access-tokens/new).

Writes data/corpus/{package}.jsonl — the persistent raw corpus that
indexer.py consumes. Idempotent: on full runs existing corpus files are
skipped (use --force to re-fetch); --only always fetches the named packages.

Rate-limit policy: reuses adapters/http_retry (backoff on 429/5xx), aborts
the whole run with a clear message when remaining quota drops below a floor
or GitHub returns a hard rate-limit 403 — never silently truncates a corpus.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from packaging.version import InvalidVersion, Version

from depguard.adapters.http_retry import UpstreamRetryError, retry_request
from depguard.core.parser import normalize_name
from depguard.ingestion.packages import PackageEntry, load_packages

GITHUB_API = "https://api.github.com"
DEFAULT_SINCE = "2021-01-01"
PAGE_SIZE = 100
REQUEST_DELAY_SECONDS = 0.2  # stay clear of GitHub secondary rate limits
RATE_LIMIT_FLOOR = 20  # abort when remaining requests drop below this

# First digit run onward, e.g. "v2.5.0" -> "2.5.0", "selenium-4.20.0" -> "4.20.0"
_VERSION_RE = re.compile(r"\d[\w.+!-]*")


class FetchError(RuntimeError):
    """Fatal fetch problem (missing token, rate limit, bad config). Aborts the run."""


class PackageFetchError(RuntimeError):
    """Per-package problem (repo missing, malformed responses). Skips one package."""


def get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        raise FetchError(
            "GITHUB_TOKEN is not set. Create a fine-grained PAT with 'Public "
            "repositories (read-only)' access at "
            "https://github.com/settings/personal-access-tokens/new, then set "
            "the GITHUB_TOKEN environment variable."
        )
    return token


def extract_version(tag: str) -> str:
    """Extract a valid PEP 440 version from a release tag, or "" if none."""
    match = _VERSION_RE.search(tag or "")
    if not match:
        return ""
    candidate = match.group(0).rstrip(".-_")
    try:
        Version(candidate)
    except InvalidVersion:
        return ""
    return candidate


def _parse_since(since: str) -> datetime:
    try:
        return datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise FetchError(f"--since must be YYYY-MM-DD, got {since!r}") from exc


class ReleaseFetcher:
    """Fetches GitHub releases for one package at a time, newest first."""

    def __init__(
        self,
        token: str,
        since: str = DEFAULT_SINCE,
        corpus_dir: Path = Path("data/corpus"),
        *,
        page_size: int = PAGE_SIZE,
        sleep=asyncio.sleep,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "depguard-ingestion",
        }
        self._since = _parse_since(since)
        self._corpus_dir = Path(corpus_dir)
        self._page_size = page_size
        self._sleep = sleep
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=30.0, follow_redirects=True  # renamed repos 301 to their new home
        )
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get(self, url: str, params: dict) -> httpx.Response:
        response = await retry_request(
            lambda: self._client.get(url, headers=self._headers, params=params),
            sleep=self._sleep,
        )
        self._check_rate_limit(response)
        return response

    def _check_rate_limit(self, response: httpx.Response) -> None:
        remaining = response.headers.get("x-ratelimit-remaining")
        reset = response.headers.get("x-ratelimit-reset")
        if response.status_code in (403, 429) and remaining == "0":
            reset_at = (
                datetime.fromtimestamp(int(reset), tz=timezone.utc).strftime("%H:%M:%S UTC")
                if reset
                else "unknown"
            )
            raise FetchError(
                f"GitHub rate limit exhausted (resets at {reset_at}). "
                "Check that GITHUB_TOKEN is set and valid, then re-run; "
                "already-fetched corpus files are skipped."
            )
        if remaining is not None and remaining.isdigit() and int(remaining) < RATE_LIMIT_FLOOR:
            raise FetchError(
                f"GitHub rate-limit floor reached ({remaining} requests left); "
                "aborting to avoid a truncated corpus. Re-run after the limit resets."
            )

    async def fetch_package(self, entry: PackageEntry) -> dict:
        """Fetch all releases for one package. Returns a summary dict.

        Uses GitHub's newest-first ordering to stop early once releases fall
        before the --since cutoff (saves pages without losing coverage).
        """
        releases: list[dict] = []
        stats = {
            "kept": 0,
            "draft": 0,
            "prerelease": 0,
            "before_since": 0,
            "empty_body": 0,
            "bad_tag": 0,
            "no_published_at": 0,
        }
        page = 1
        while True:
            try:
                response = await self._get(
                    f"{GITHUB_API}/repos/{entry.repo}/releases",
                    params={"per_page": self._page_size, "page": page},
                )
            except UpstreamRetryError as exc:
                # Exhausted retries on one package: skip it, keep the run alive.
                raise PackageFetchError(f"upstream failed after retries: {exc}") from exc
            if response.status_code == 404:
                raise PackageFetchError(f"repository not found: {entry.repo}")
            response.raise_for_status()
            batch = response.json()
            if not isinstance(batch, list):
                raise PackageFetchError(f"unexpected response shape for {entry.repo}")
            if not batch:
                break

            stop = False
            for release in batch:
                if release.get("draft"):
                    stats["draft"] += 1
                    continue
                if release.get("prerelease"):
                    stats["prerelease"] += 1
                    continue
                published = release.get("published_at")
                if not published:
                    stats["no_published_at"] += 1
                    continue
                published_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
                if published_dt < self._since:
                    stats["before_since"] += 1
                    stop = True  # releases come newest-first: nothing newer follows
                    break
                version = extract_version(release.get("tag_name") or "")
                if not version:
                    stats["bad_tag"] += 1
                    continue
                body = release.get("body") or ""
                if not body.strip():
                    stats["empty_body"] += 1
                    continue
                releases.append(
                    {
                        "package": entry.name,
                        "repo": entry.repo,
                        "tag": release.get("tag_name") or "",
                        "version": version,
                        "name": release.get("name") or "",
                        "published_at": published,
                        "url": release.get("html_url") or "",
                        "body": body,
                    }
                )
                stats["kept"] += 1

            if stop or len(batch) < self._page_size:
                break
            page += 1
            await self._sleep(REQUEST_DELAY_SECONDS)

        return {"entry": entry, "releases": releases, "stats": stats}


def write_corpus(corpus_dir: Path, package: str, releases: list[dict]) -> Path:
    """Write one package's releases as JSONL (one record per line)."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    path = corpus_dir / f"{package}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in releases:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


async def run(args: argparse.Namespace, *, client: httpx.AsyncClient | None = None) -> int:
    token = get_token()
    registry = load_packages()
    corpus_dir = Path(args.corpus)

    if args.only:
        wanted = {normalize_name(name) for name in args.only}
        unknown = wanted - {entry.name for entry in registry}
        if unknown:
            raise FetchError(f"not in the registry (edit packages.json): {sorted(unknown)}")
        packages = [entry for entry in registry if entry.name in wanted]
    else:
        packages = registry

    fetcher = ReleaseFetcher(
        token, since=args.since, corpus_dir=corpus_dir, client=client
    )
    failures: list[str] = []
    fetched = skipped = 0
    try:
        for entry in packages:
            out_path = corpus_dir / f"{entry.name}.jsonl"
            if out_path.exists() and not args.force and not args.only:
                print(f"  [skip] {entry.name}: corpus exists (use --force to re-fetch)")
                skipped += 1
                continue
            try:
                result = await fetcher.fetch_package(entry)
            except PackageFetchError as exc:
                print(f"  [fail] {entry.name}: {exc}")
                failures.append(entry.name)
                continue
            path = write_corpus(corpus_dir, entry.name, result["releases"])
            stats = result["stats"]
            fetched += 1
            print(
                f"  [ok] {entry.name}: {stats['kept']} releases kept "
                f"({stats['before_since']} before {args.since}, "
                f"{stats['prerelease']} prerelease, {stats['draft']} draft, "
                f"{stats['empty_body']} without notes, {stats['bad_tag']} bad tags) "
                f"-> {path}"
            )
    finally:
        await fetcher.aclose()

    print(
        f"\nDone: {fetched} fetched, {skipped} skipped, "
        f"{len(failures)} failed{': ' + ', '.join(failures) if failures else ''}"
    )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch GitHub releases into the corpus")
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated package names to fetch (ignores existing corpus files)",
    )
    parser.add_argument("--since", default=DEFAULT_SINCE, help="YYYY-MM-DD cutoff (default: 2021-01-01)")
    parser.add_argument("--force", action="store_true", help="re-fetch even if corpus files exist")
    parser.add_argument("--corpus", default="data/corpus", help="corpus output directory")
    args = parser.parse_args(argv)
    args.only = [name for name in args.only.split(",") if name.strip()]

    try:
        return asyncio.run(run(args))
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

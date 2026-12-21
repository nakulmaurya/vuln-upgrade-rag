"""Unit tests for ingestion/fetch_releases.py using httpx.MockTransport."""

import argparse
import json

import httpx
import pytest

from depguard.ingestion.fetch_releases import (
    FetchError,
    PackageFetchError,
    ReleaseFetcher,
    extract_version,
    get_token,
    run,
    write_corpus,
)
from depguard.ingestion.packages import PackageEntry, find_package


async def noop_sleep(_seconds: float) -> None:
    pass


def make_release(tag="v1.0.0", published="2023-06-01T00:00:00Z", body="Some notes", **overrides):
    release = {
        "tag_name": tag,
        "name": f"Release {tag}",
        "draft": False,
        "prerelease": False,
        "published_at": published,
        "html_url": f"https://github.com/o/r/releases/{tag}",
        "body": body,
    }
    release.update(overrides)
    return release


class FakeGitHub:
    """Serves canned /repos/{repo}/releases pages and records requests."""

    def __init__(self, pages: dict[str, list[list[dict]]]):
        # repo -> list of pages, each page a list of release dicts
        self.pages = pages
        self.calls: list[tuple[str, int]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/repos/" in path and path.endswith("/releases"):
            repo = path.split("/repos/")[1].rsplit("/releases", 1)[0]
            if repo not in self.pages:
                return httpx.Response(404)  # unknown repo, like real GitHub
            page = int(request.url.params.get("page", "1"))
            self.calls.append((repo, page))
            page_list = self.pages[repo]
            if page <= len(page_list):
                return httpx.Response(200, json=page_list[page - 1])
            return httpx.Response(200, json=[])
        return httpx.Response(404)


def make_fetcher(fake, tmp_path, **kwargs) -> ReleaseFetcher:
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return ReleaseFetcher(
        "test-token",
        corpus_dir=tmp_path / "corpus",
        sleep=noop_sleep,
        client=client,
        **kwargs,
    )


class TestExtractVersion:
    @pytest.mark.parametrize(
        "tag,expected",
        [
            ("v1.2.3", "1.2.3"),
            ("1.2.3", "1.2.3"),
            ("pydantic-v2.5.0", "2.5.0"),
            ("selenium-4.20.0", "4.20.0"),
            ("jax-v0.4.26", "0.4.26"),
            ("release_3.1.0", "3.1.0"),
            ("v2.0.0rc1", "2.0.0rc1"),
            ("v2.0.0-rc1", "2.0.0-rc1"),  # PEP 440 accepts the separator form
            ("1!2.0", "1!2.0"),
        ],
    )
    def test_valid_tags(self, tag, expected):
        assert extract_version(tag) == expected

    @pytest.mark.parametrize("tag", ["", "not-a-version", "###"])
    def test_invalid_tags(self, tag):
        assert extract_version(tag) == ""


class TestGetToken:
    def test_missing_token_raises_with_guide(self, monkeypatch):
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        with pytest.raises(FetchError, match="GITHUB_TOKEN"):
            get_token()

    def test_token_read_from_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "github_pat_x")
        assert get_token() == "github_pat_x"


class TestFetchPackage:
    async def test_happy_path_keeps_releases(self, tmp_path):
        fake = FakeGitHub({"acme/pkg": [[make_release(), make_release(tag="v1.1.0")]]})
        fetcher = make_fetcher(fake, tmp_path)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["kept"] == 2
        first = result["releases"][0]
        assert first["package"] == "acme-pkg"
        assert first["version"] == "1.0.0"
        assert first["body"] == "Some notes"

    async def test_drafts_and_prereleases_skipped(self, tmp_path):
        fake = FakeGitHub(
            {"acme/pkg": [[
                make_release(draft=True),
                make_release(tag="v1.1.0", prerelease=True),
                make_release(),
            ]]}
        )
        fetcher = make_fetcher(fake, tmp_path)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["kept"] == 1
        assert result["stats"]["draft"] == 1
        assert result["stats"]["prerelease"] == 1

    async def test_before_since_early_stops_pagination(self, tmp_path):
        # GitHub returns releases newest-first: an old item means everything
        # after it in the page is older too, so fetching can stop there.
        fake = FakeGitHub(
            {"acme/pkg": [
                [make_release(tag="v9.9.9"), make_release(published="2020-01-01T00:00:00Z")],
                [make_release(tag="v8.8.8")],  # would exist but must never be requested
            ]}
        )
        fetcher = make_fetcher(fake, tmp_path)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["before_since"] == 1
        assert result["stats"]["kept"] == 1  # the newer release listed before the old one
        assert all(page == 1 for _, page in fake.calls)

    async def test_empty_body_counted_and_skipped(self, tmp_path):
        fake = FakeGitHub({"acme/pkg": [[make_release(body=None), make_release()]]})
        fetcher = make_fetcher(fake, tmp_path)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["empty_body"] == 1
        assert result["stats"]["kept"] == 1

    async def test_bad_tag_counted_and_skipped(self, tmp_path):
        fake = FakeGitHub({"acme/pkg": [[make_release(tag="annual-release"), make_release()]]})
        fetcher = make_fetcher(fake, tmp_path)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["bad_tag"] == 1
        assert result["stats"]["kept"] == 1

    async def test_pagination_fetches_all_pages(self, tmp_path):
        fake = FakeGitHub(
            {"acme/pkg": [
                [make_release(tag=f"v1.0.{i}") for i in range(3)],
                [make_release(tag="v1.1.0")],
            ]}
        )
        fetcher = make_fetcher(fake, tmp_path, page_size=3)
        result = await fetcher.fetch_package(PackageEntry(name="acme-pkg", repo="acme/pkg"))
        assert result["stats"]["kept"] == 4
        assert [(repo, page) for repo, page in fake.calls] == [("acme/pkg", 1), ("acme/pkg", 2)]

    async def test_repo_404_raises_package_error(self, tmp_path):
        fetcher = make_fetcher(FakeGitHub({}), tmp_path)
        with pytest.raises(PackageFetchError, match="not found"):
            await fetcher.fetch_package(PackageEntry(name="ghost", repo="ghost/ghost"))

    async def test_hard_rate_limit_403_aborts(self, tmp_path):
        class RateLimited:
            async def __call__(self, request):
                return httpx.Response(
                    403,
                    headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1900000000"},
                )

        client = httpx.AsyncClient(transport=httpx.MockTransport(RateLimited()))
        fetcher = ReleaseFetcher("t", corpus_dir=tmp_path, sleep=noop_sleep, client=client)
        with pytest.raises(FetchError, match="rate limit"):
            await fetcher.fetch_package(PackageEntry(name="x", repo="a/b"))

    async def test_low_remaining_quota_aborts_proactively(self, tmp_path):
        class LowQuota:
            async def __call__(self, request):
                return httpx.Response(200, json=[make_release()], headers={
                    "x-ratelimit-remaining": "3",
                })

        client = httpx.AsyncClient(transport=httpx.MockTransport(LowQuota()))
        fetcher = ReleaseFetcher("t", corpus_dir=tmp_path, sleep=noop_sleep, client=client)
        with pytest.raises(FetchError, match="floor"):
            await fetcher.fetch_package(PackageEntry(name="x", repo="a/b"))

    async def test_retry_on_500_then_success(self, tmp_path):
        class Flaky:
            def __init__(self):
                self.calls = 0

            async def __call__(self, request):
                self.calls += 1
                if self.calls == 1:
                    return httpx.Response(500)
                return httpx.Response(200, json=[make_release()])

        flaky = Flaky()
        client = httpx.AsyncClient(transport=httpx.MockTransport(flaky))
        fetcher = ReleaseFetcher("t", corpus_dir=tmp_path, sleep=noop_sleep, client=client)
        result = await fetcher.fetch_package(PackageEntry(name="x", repo="a/b"))
        assert result["stats"]["kept"] == 1
        assert flaky.calls == 2

    async def test_persistent_5xx_is_package_error_not_run_killer(self, tmp_path):
        class AlwaysDown:
            async def __call__(self, request):
                return httpx.Response(504)

        client = httpx.AsyncClient(transport=httpx.MockTransport(AlwaysDown()))
        fetcher = ReleaseFetcher("t", corpus_dir=tmp_path, sleep=noop_sleep, client=client)
        with pytest.raises(PackageFetchError, match="upstream"):
            await fetcher.fetch_package(PackageEntry(name="x", repo="a/b"))


class TestWriteCorpus:
    def test_jsonl_round_trip(self, tmp_path):
        releases = [
            {"package": "x", "version": "1.0.0", "body": "notes"},
            {"package": "x", "version": "1.1.0", "body": "more"},
        ]
        path = write_corpus(tmp_path, "x", releases)
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["version"] == "1.0.0"


class TestRun:
    @staticmethod
    def make_args(tmp_path, only=None, force=False):
        return argparse.Namespace(
            only=only or [], since="2021-01-01", force=force, corpus=str(tmp_path / "corpus")
        )

    async def test_run_fetches_and_skips_existing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        # Narrow the registry to one package so this test exercises run()'s
        # full-run skip logic without faking 133 repositories.
        monkeypatch.setattr(
            "depguard.ingestion.fetch_releases.load_packages",
            lambda: [find_package("fastapi")],
        )
        fake = FakeGitHub({"fastapi/fastapi": [[make_release()]]})
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))

        args = self.make_args(tmp_path)
        assert await run(args, client=client) == 0
        assert (tmp_path / "corpus" / "fastapi.jsonl").exists()

        calls_before = len(fake.calls)
        assert await run(args, client=client) == 0  # second run skips
        assert len(fake.calls) == calls_before

        args_force = self.make_args(tmp_path, force=True)
        assert await run(args_force, client=client) == 0  # --force re-fetches
        assert len(fake.calls) > calls_before

    async def test_run_only_unknown_package_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        with pytest.raises(FetchError, match="not in the registry"):
            await run(self.make_args(tmp_path, only=["no-such-package"]))

    async def test_run_continues_after_package_failure(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        fake = FakeGitHub({"fastapi/fastapi": [[make_release()]]})  # pydantic repo absent
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        args = self.make_args(tmp_path, only=["pydantic", "fastapi"])
        exit_code = await run(args, client=client)
        assert exit_code == 1  # pydantic failed, fastapi succeeded
        assert (tmp_path / "corpus" / "fastapi.jsonl").exists()
        assert not (tmp_path / "corpus" / "pydantic.jsonl").exists()

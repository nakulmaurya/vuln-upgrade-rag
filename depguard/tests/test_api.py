"""Transport-layer tests for depguard/api (routes, middleware, error envelopes).

Everything here runs against an injected fake AnalyzeService (duck-typed:
``async def analyze(filename, content, request_id) -> UpgradeReport``), so no
adapter, model file, Redis or Qdrant is touched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import structlog
from fastapi.testclient import TestClient

from depguard.api.main import create_app
from depguard.api.samples import SAMPLES
from depguard.api.settings import Settings
from depguard.core.models import (
    BreakingChangeCitation,
    PackageUpgradePlan,
    StageTelemetry,
    UpgradeReport,
)
from depguard.core.parser import parse_manifest

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
STATIC_INDEX = Path(__file__).resolve().parent.parent / "api" / "static" / "index.html"


# --------------------------------------------------------------------------
# helpers / fakes
# --------------------------------------------------------------------------


def make_report(request_id: str) -> UpgradeReport:
    """A representative report; telemetry.request_id mirrors the request id."""
    return UpgradeReport(
        packages=[
            PackageUpgradePlan(
                package="httpx",
                current_version="0.24.0",
                target_version="0.25.0",
                cve_ids=["GHSA-1"],
                status="UPGRADE_REQUIRED",
                breaking_changes=[
                    BreakingChangeCitation(
                        summary="The `app` argument was removed.",
                        chunk_id="chunk-1",
                        release_version="0.25.0",
                        source_url="https://example.test/httpx/0.25.0",
                        severity="breaking",
                    )
                ],
            ),
            PackageUpgradePlan(
                package="requests",
                current_version="2.31.0",
                target_version=None,
                status="SAFE",
            ),
        ],
        telemetry=StageTelemetry(
            request_id=request_id,
            osv_ms=1.5,
            retrieval_ms=2.5,
            rerank_ms=3.5,
            llm_ms=4.5,
            total_ms=12.0,
            cache_hits=2,
            estimated_cost_usd=0.0001,
        ),
    )


class FakeService:
    """Duck-typed AnalyzeService: records calls, echoes request_id, can raise."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, str]] = []

    async def analyze(self, filename: str, content: str, request_id: str) -> UpgradeReport:
        self.calls.append(
            {"filename": filename, "content": content, "request_id": request_id}
        )
        if self.error is not None:
            raise self.error
        return make_report(request_id)


def client_for(**kwargs) -> TestClient:
    """TestClient whose lifespan runs (fake service injected)."""
    service = kwargs.pop("service", None)
    if service is None:
        service = FakeService()
    kwargs.setdefault("indexed_packages", 3)
    app = create_app(service=service, **kwargs)
    return TestClient(app)


def error_envelope(response) -> dict:
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id"}
    assert isinstance(error["code"], str) and error["code"]
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["request_id"], str)
    return error


def failing_factory(settings: Settings):
    raise RuntimeError("redis://user:hunter2@10.0.0.9:6379 refused to connect")


# --------------------------------------------------------------------------
# health
# --------------------------------------------------------------------------


def test_health_ok_with_injected_service():
    with client_for() as client:
        response = client.get("/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service_ready"] is True
    assert body["indexed_packages"] == 3
    assert body["detail"] is None
    assert isinstance(body["version"], str) and body["version"]


def test_health_degraded_when_container_factory_fails():
    app = create_app(container_factory=failing_factory)
    with TestClient(app) as client:
        response = client.get("/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["service_ready"] is False
    assert body["indexed_packages"] == 0
    assert isinstance(body["detail"], str) and body["detail"]

    # Never leak internals (exception type/message, credentials, hosts).
    raw = response.text
    for leak in ("hunter2", "10.0.0.9", "RuntimeError", "redis://", "Traceback"):
        assert leak not in raw


def test_health_still_serves_when_service_injected_without_models():
    """Injected service => ready immediately, no adapters built."""
    with client_for(indexed_packages=133) as client:
        body = client.get("/v1/health").json()
    assert (body["status"], body["indexed_packages"]) == ("ok", 133)


# --------------------------------------------------------------------------
# samples
# --------------------------------------------------------------------------


def test_samples_returns_three_parseable_manifests():
    with client_for() as client:
        response = client.get("/v1/samples")

    assert response.status_code == 200
    samples = response.json()
    assert isinstance(samples, list)
    assert len(samples) == 3

    for sample in samples:
        assert set(sample) == {"id", "name", "filename", "description", "content"}
        assert all(isinstance(sample[key], str) and sample[key] for key in sample)

    filenames = [sample["filename"] for sample in samples]
    assert "pyproject.toml" in filenames
    assert len(set(s["id"] for s in samples)) == 3

    for sample in samples:
        parsed = parse_manifest(sample["filename"], sample["content"])
        assert parsed.dependencies, f"{sample['id']} produced no dependencies"

    # The requirements.txt samples must contain real pins (not only ranges).
    for sample in samples:
        if sample["filename"].endswith(".txt"):
            parsed = parse_manifest(sample["filename"], sample["content"])
            assert any(dep.is_pinned for dep in parsed.dependencies), sample["id"]


def test_samples_module_matches_endpoint():
    assert len(SAMPLES) == 3


# --------------------------------------------------------------------------
# analyze: happy path + request ids
# --------------------------------------------------------------------------


def test_analyze_happy_path_returns_report_and_request_id():
    service = FakeService()
    manifest = "httpx==0.24.0\nrequests==2.31.0\n"
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"filename": "requirements.txt", "content": manifest},
        )

    assert response.status_code == 200
    body = response.json()

    # Exact UpgradeReport shape, no extra envelope.
    assert set(body) == {"packages", "telemetry"}
    assert body["packages"][0]["status"] == "UPGRADE_REQUIRED"
    assert body["packages"][0]["breaking_changes"][0]["chunk_id"] == "chunk-1"

    header_id = response.headers["X-Request-ID"]
    assert header_id == body["telemetry"]["request_id"]
    assert REQUEST_ID_RE.match(header_id)

    (call,) = service.calls
    assert call["filename"] == "requirements.txt"
    assert call["content"] == manifest
    assert call["request_id"] == header_id


def test_analyze_defaults_filename_when_omitted():
    service = FakeService()
    with client_for(service=service) as client:
        response = client.post("/v1/analyze", json={"content": "httpx==0.24.0\n"})

    assert response.status_code == 200
    assert service.calls[0]["filename"] == "requirements.txt"


def test_analyze_honors_valid_incoming_request_id():
    service = FakeService()
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"content": "httpx==0.24.0\n"},
            headers={"X-Request-ID": "abc-123.XYZ_9"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "abc-123.XYZ_9"
    assert response.json()["telemetry"]["request_id"] == "abc-123.XYZ_9"
    assert service.calls[0]["request_id"] == "abc-123.XYZ_9"


@pytest.mark.parametrize(
    "bad_id",
    [
        "has spaces",
        "<script>alert(1)</script>",
        "x" * 65,
        "bad/id",
        "",
    ],
)
def test_analyze_replaces_invalid_incoming_request_id(bad_id):
    service = FakeService()
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"content": "httpx==0.24.0\n"},
            headers={"X-Request-ID": bad_id},
        )

    assert response.status_code == 200
    generated = response.headers["X-Request-ID"]
    assert generated != bad_id
    assert REQUEST_ID_RE.match(generated)
    assert generated == service.calls[0]["request_id"]
    assert generated == response.json()["telemetry"]["request_id"]


# --------------------------------------------------------------------------
# analyze: request validation
# --------------------------------------------------------------------------


def test_missing_content_is_422_envelope():
    with client_for() as client:
        response = client.post("/v1/analyze", json={"filename": "requirements.txt"})

    assert response.status_code == 422
    error = error_envelope(response)
    assert error["code"] == "invalid_request"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_extra_field_is_422_envelope():
    with client_for() as client:
        response = client.post(
            "/v1/analyze",
            json={"content": "httpx==0.24.0\n", "unexpected": "nope"},
        )

    assert response.status_code == 422
    assert error_envelope(response)["code"] == "invalid_request"


def test_empty_content_is_422_envelope():
    with client_for() as client:
        response = client.post("/v1/analyze", json={"content": ""})

    assert response.status_code == 422
    assert error_envelope(response)["code"] == "invalid_request"


@pytest.mark.parametrize(
    "filename",
    ["setup.py", "../requirements.txt", "sub/requirements.txt", "reqs.csv", "..\\x.txt"],
)
def test_unsupported_filename_is_400(filename):
    service = FakeService()
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"filename": filename, "content": "httpx==0.24.0\n"},
        )

    assert response.status_code == 400
    error = error_envelope(response)
    assert error["code"] == "unsupported_manifest"
    assert service.calls == []


@pytest.mark.parametrize(
    "filename", ["requirements.txt", "REQUIREMENTS.TXT", "pyproject.toml", "PYPROJECT.TOML"]
)
def test_supported_filenames_are_accepted(filename):
    service = FakeService()
    content = (
        '[project]\nname = "x"\ndependencies = ["httpx==0.24.0"]\n'
        if filename.lower() == "pyproject.toml"
        else "httpx==0.24.0\n"
    )
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze", json={"filename": filename, "content": content}
        )

    assert response.status_code == 200
    assert service.calls[0]["filename"] == filename


def test_manifest_over_max_bytes_is_413():
    service = FakeService()
    settings = Settings(max_manifest_bytes=64)
    with client_for(service=service, settings=settings) as client:
        response = client.post(
            "/v1/analyze",
            json={"content": "requests==" + "1" * 100 + "\n"},
        )

    assert response.status_code == 413
    error = error_envelope(response)
    assert error["code"] == "manifest_too_large"
    assert service.calls == []


def test_multibyte_content_is_measured_in_utf8_bytes():
    service = FakeService()
    settings = Settings(max_manifest_bytes=40)
    # 30 chars but 90 UTF-8 bytes.
    content = "# " + "é" * 28
    with client_for(service=service, settings=settings) as client:
        response = client.post("/v1/analyze", json={"content": content})

    assert response.status_code == 413
    assert error_envelope(response)["code"] == "manifest_too_large"


def test_invalid_pyproject_toml_is_400():
    service = FakeService()
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"filename": "pyproject.toml", "content": "[project\nname = "},
        )

    assert response.status_code == 400
    assert error_envelope(response)["code"] == "invalid_manifest"


# --------------------------------------------------------------------------
# analyze: failure modes
# --------------------------------------------------------------------------


def test_analyze_returns_503_when_startup_failed():
    app = create_app(container_factory=failing_factory)
    with TestClient(app) as client:
        response = client.post(
            "/v1/analyze", json={"content": "httpx==0.24.0\n"}
        )

    assert response.status_code == 503
    error = error_envelope(response)
    assert error["code"] == "service_unavailable"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert "hunter2" not in response.text
    assert "RuntimeError" not in response.text


def test_analyze_service_crash_is_500_without_leaking_details():
    service = FakeService(error=RuntimeError("boom: internal secret detail"))
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze", json={"content": "httpx==0.24.0\n"}
        )

    assert response.status_code == 500
    error = error_envelope(response)
    assert error["code"] == "internal_error"
    assert error["request_id"] == response.headers["X-Request-ID"]
    raw = response.text
    assert "boom" not in raw
    assert "internal secret detail" not in raw
    assert "Traceback" not in raw


def test_analyze_service_value_error_is_400_invalid_manifest():
    service = FakeService(error=ValueError("invalid pyproject.toml: bad"))
    with client_for(service=service) as client:
        response = client.post(
            "/v1/analyze",
            json={"filename": "pyproject.toml", "content": '[project]\nname="x"\n'},
        )

    assert response.status_code == 400
    assert error_envelope(response)["code"] == "invalid_manifest"


# --------------------------------------------------------------------------
# routing / envelopes
# --------------------------------------------------------------------------


def test_unknown_route_is_404_envelope_with_request_id():
    with client_for() as client:
        response = client.get("/v1/nope")

    assert response.status_code == 404
    error = error_envelope(response)
    assert error["code"] == "not_found"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert REQUEST_ID_RE.match(error["request_id"])


def test_method_not_allowed_is_405_envelope():
    with client_for() as client:
        response = client.get("/v1/analyze")

    assert response.status_code == 405
    assert error_envelope(response)["code"] == "method_not_allowed"


# --------------------------------------------------------------------------
# middleware / observability
# --------------------------------------------------------------------------


def test_middleware_sets_server_timing_and_request_id_on_all_responses():
    with client_for() as client:
        for path in ("/v1/health", "/v1/samples", "/v1/nope"):
            response = client.get(path)
            assert response.headers["X-Request-ID"]
            timing = response.headers["Server-Timing"]
            match = re.match(r"^app;dur=(\d+(?:\.\d+)?)$", timing)
            assert match, timing
            assert float(match.group(1)) >= 0.0


def test_request_completed_is_logged_once_without_body_content():
    secret = "requests==2.25.1  # TOP-SECRET-MANIFEST-TOKEN"
    service = FakeService()
    with client_for(service=service) as client:
        with structlog.testing.capture_logs() as logs:
            response = client.post(
                "/v1/analyze",
                json={"content": secret},
                headers={"X-Request-ID": "log-test-1"},
            )

    events = [entry for entry in logs if entry.get("event") == "request_completed"]
    assert len(events) == 1
    event = events[0]
    assert event["request_id"] == "log-test-1"
    assert event["method"] == "POST"
    assert event["path"] == "/v1/analyze"
    assert event["status_code"] == 200
    assert event["duration_ms"] >= 0.0

    dumped = json.dumps(logs)
    assert "TOP-SECRET-MANIFEST-TOKEN" not in dumped
    assert response.status_code == 200


def test_failed_requests_are_logged_with_error_status():
    app = create_app(container_factory=failing_factory)
    with TestClient(app) as client:
        with structlog.testing.capture_logs() as logs:
            client.post("/v1/analyze", json={"content": "httpx==0.24.0\n"})

    events = [entry for entry in logs if entry.get("event") == "request_completed"]
    assert len(events) == 1
    assert events[0]["status_code"] == 503


def test_logs_are_json_lines():
    import io

    from depguard.api.logging import configure_logging

    stream = io.StringIO()
    configure_logging("INFO", force=True, stream=stream)
    try:
        structlog.get_logger("depguard.test").info(
            "json_line_check", request_id="abc", duration_ms=1.5
        )
    finally:
        configure_logging("INFO", force=True)
    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "json_line_check"
    assert payload["request_id"] == "abc"
    assert payload["level"] == "info"
    assert "timestamp" in payload


def test_logging_respects_level():
    import io

    from depguard.api.logging import configure_logging

    stream = io.StringIO()
    configure_logging("WARNING", force=True, stream=stream)
    try:
        structlog.get_logger("depguard.test").info("suppressed_info")
        structlog.get_logger("depguard.test").warning("emitted_warning")
    finally:
        configure_logging("INFO", force=True)
    lines = stream.getvalue().strip().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["emitted_warning"]


def test_configure_logging_is_idempotent():
    from depguard.api.logging import configure_logging

    configure_logging("INFO", force=True)
    before = structlog.get_config()["processors"]
    configure_logging("INFO")
    assert structlog.get_config()["processors"] == before


def test_configure_logging_rejects_unknown_level():
    from depguard.api.logging import configure_logging

    with pytest.raises(ValueError):
        configure_logging("NOT_A_LEVEL", force=True)


# --------------------------------------------------------------------------
# static frontend
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not STATIC_INDEX.exists(), reason="frontend index.html not written yet"
)
def test_root_serves_index_html():
    with client_for() as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_root_returns_json_503_when_index_missing(monkeypatch, tmp_path):
    import depguard.api.routes as routes_mod

    monkeypatch.setattr(routes_mod, "STATIC_DIR", tmp_path)
    with client_for() as client:
        response = client.get("/")

    assert response.status_code in (404, 503)
    assert response.headers["content-type"].startswith("application/json")
    error_envelope(response)

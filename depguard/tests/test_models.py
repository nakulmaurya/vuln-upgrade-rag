"""Unit tests for core/models.py: contract defaults and validation."""

import pytest
from pydantic import ValidationError

from depguard.core.models import (
    BreakingChangeCitation,
    PackageUpgradePlan,
    ParsedManifest,
    StageTelemetry,
    UpgradeReport,
    Vuln,
)


class TestPackageUpgradePlan:
    def test_list_fields_default_to_empty(self):
        plan = PackageUpgradePlan(
            package="fastapi",
            current_version="0.95.0",
            target_version="0.115.0",
            status="UPGRADE_REQUIRED",
        )
        assert plan.cve_ids == []
        assert plan.breaking_changes == []

    def test_target_version_may_be_none(self):
        plan = PackageUpgradePlan(
            package="requests",
            current_version="2.0.0",
            target_version=None,
            status="SAFE",
        )
        assert plan.target_version is None

    def test_invalid_status_rejected(self):
        with pytest.raises(ValidationError):
            PackageUpgradePlan(
                package="x",
                current_version="1.0.0",
                target_version=None,
                status="NOT_A_STATUS",
            )


class TestBreakingChangeCitation:
    def test_valid_severities_accepted(self):
        for severity in ("breaking", "deprecation", "behavior_change"):
            citation = BreakingChangeCitation(
                summary="s",
                chunk_id="abc123",
                release_version="1.0.0",
                source_url="https://example.com",
                severity=severity,
            )
            assert citation.severity == severity

    def test_invalid_severity_rejected(self):
        with pytest.raises(ValidationError):
            BreakingChangeCitation(
                summary="s",
                chunk_id="abc123",
                release_version="1.0.0",
                source_url="https://example.com",
                severity="catastrophic",
            )


class TestVuln:
    def test_defaults(self):
        vuln = Vuln(vuln_id="GHSA-xxxx", package="urllib3")
        assert vuln.summary == ""
        assert vuln.fixed_versions == []


class TestParsedManifest:
    def test_defaults(self):
        manifest = ParsedManifest()
        assert manifest.dependencies == []
        assert manifest.warnings == []


class TestUpgradeReportRoundTrip:
    def test_model_dump_and_validate_round_trip(self):
        report = UpgradeReport(
            packages=[
                PackageUpgradePlan(
                    package="pydantic",
                    current_version="1.10.0",
                    target_version="2.5.0",
                    cve_ids=["CVE-2024-1234"],
                    status="UPGRADE_REQUIRED",
                    breaking_changes=[
                        BreakingChangeCitation(
                            summary="v2 rewrote the validation API",
                            chunk_id="a1b2c3d4e5f60718",
                            release_version="2.0.0",
                            source_url="https://github.com/pydantic/pydantic/releases",
                            severity="breaking",
                        )
                    ],
                )
            ],
            telemetry=StageTelemetry(
                request_id="req-001",
                osv_ms=120.0,
                retrieval_ms=45.0,
                rerank_ms=30.0,
                llm_ms=250.0,
                total_ms=445.0,
                cache_hits=3,
                estimated_cost_usd=0.002,
            ),
        )
        restored = UpgradeReport.model_validate(report.model_dump())
        assert restored == report
        assert restored.packages[0].breaking_changes[0].chunk_id == "a1b2c3d4e5f60718"

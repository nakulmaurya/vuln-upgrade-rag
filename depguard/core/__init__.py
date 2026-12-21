"""DepGuard core: pure business logic and domain models (zero I/O).

Anything that touches the network, filesystem, or environment belongs in
adapters/ and must be reached only through the Protocols in ``ports``.
"""

from depguard.core.fusion import (
    ABSTENTION_THRESHOLD,
    RRF_K,
    apply_abstention,
    rrf_fuse,
    validate_citations,
)
from depguard.core.models import (
    BreakingChangeCitation,
    DependencySpec,
    FusedChunk,
    ParsedManifest,
    PackageUpgradePlan,
    RerankedChunk,
    RetrievalChunk,
    StageTelemetry,
    UpgradeReport,
    Vuln,
)
from depguard.core.parser import parse_manifest, parse_pyproject, parse_requirements
from depguard.core.semver_ops import (
    VersionParseError,
    compare_versions,
    is_within_bounds,
    minimal_safe_target,
    parse_version,
    to_version_int,
)

__all__ = [
    "ABSTENTION_THRESHOLD",
    "RRF_K",
    "BreakingChangeCitation",
    "DependencySpec",
    "FusedChunk",
    "PackageUpgradePlan",
    "ParsedManifest",
    "RerankedChunk",
    "RetrievalChunk",
    "StageTelemetry",
    "UpgradeReport",
    "VersionParseError",
    "Vuln",
    "apply_abstention",
    "compare_versions",
    "is_within_bounds",
    "minimal_safe_target",
    "parse_manifest",
    "parse_pyproject",
    "parse_requirements",
    "parse_version",
    "rrf_fuse",
    "to_version_int",
    "validate_citations",
]

"""Pure semver arithmetic: comparison, integer encoding, minimal safe targets.

Vector stores cannot compare semver strings ("2.10.0" vs "2.2.0"), so each
release version is encoded offline into a monotonic integer:
``version_int = major * 1_000_000 + minor * 1_000 + patch``.
Queries then pre-filter with ``current_int < version_int <= target_int``.

Pre-release / post-release / epoch segments are ignored by the integer
encoding: the curated corpus only indexes final GitHub release versions.
"""

from __future__ import annotations

from packaging.version import InvalidVersion, Version

MAJOR_WEIGHT = 1_000_000
MINOR_WEIGHT = 1_000
MAX_COMPONENT = 999


class VersionParseError(ValueError):
    """Raised when a version string is not valid PEP 440."""


def parse_version(version: str) -> Version:
    """Parse a PEP 440 version string, raising VersionParseError on failure."""
    try:
        return Version(version)
    except InvalidVersion as exc:
        raise VersionParseError(f"invalid version string: {version!r}") from exc


def compare_versions(left: str, right: str) -> int:
    """Return -1, 0, or 1 comparing two version strings semantically."""
    a, b = parse_version(left), parse_version(right)
    return (a > b) - (a < b)


def to_version_int(version: str) -> int:
    """Encode major.minor.patch into a monotonic integer for pre-filtering."""
    v = parse_version(version)
    major = min(v.major, MAX_COMPONENT)
    minor = min(v.minor, MAX_COMPONENT)
    patch = min(v.micro, MAX_COMPONENT)
    return major * MAJOR_WEIGHT + minor * MINOR_WEIGHT + patch


def is_within_bounds(release_version: str, current_version: str, target_version: str) -> bool:
    """Strict version-bounds check: current < release <= target."""
    release = parse_version(release_version)
    current = parse_version(current_version)
    target = parse_version(target_version)
    return current < release <= target


def minimal_safe_target(current_version: str, fixed_versions: list[str]) -> str | None:
    """Smallest final (non-prerelease) fixed version strictly greater than current.

    Returns None when no listed fix qualifies (no fixes at all, every fix is
    a pre-release, or all fixes are <= the current version). Invalid entries
    in fixed_versions are skipped rather than failing the calculation.
    """
    current = parse_version(current_version)
    candidates: list[Version] = []
    for raw in fixed_versions:
        try:
            fixed = parse_version(raw)
        except VersionParseError:
            continue
        if fixed > current and not fixed.is_prerelease:
            candidates.append(fixed)
    return str(min(candidates)) if candidates else None


def minimal_target_for_all(
    current_version: str, fixed_version_sets: list[list[str]]
) -> str | None:
    """Smallest final version that resolves *every* vulnerability at once.

    Each inner list is one vulnerability's ``fixed_versions``. Per
    vulnerability the minimal qualifying fix is found, then the maximum of
    those minima is the earliest release that fixes them all (e.g. CVE-A
    fixed in 2.1.0 and CVE-B fixed in 2.3.0 requires upgrading to 2.3.0).

    Returns None when any vulnerability has no qualifying fix above the
    current version: no single target resolves all active CVEs.
    """
    current = parse_version(current_version)
    required: list[Version] = []
    for fixed_versions in fixed_version_sets:
        candidates: list[Version] = []
        for raw in fixed_versions:
            try:
                fixed = parse_version(raw)
            except VersionParseError:
                continue
            if fixed > current and not fixed.is_prerelease:
                candidates.append(fixed)
        if not candidates:
            return None
        required.append(min(candidates))
    if not required:
        return None
    return str(max(required))

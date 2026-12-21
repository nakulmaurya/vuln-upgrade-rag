"""Unit tests for core/semver_ops.py: comparison, encoding, minimal safe targets."""

import pytest

from depguard.core.semver_ops import (
    VersionParseError,
    compare_versions,
    is_within_bounds,
    minimal_safe_target,
    minimal_target_for_all,
    parse_version,
    to_version_int,
)


class TestVersionIntEncoding:
    def test_basic_encoding(self):
        assert to_version_int("2.10.0") == 2 * 1_000_000 + 10 * 1_000 + 0
        assert to_version_int("2.2.0") == 2 * 1_000_000 + 2 * 1_000 + 0
        assert to_version_int("0.30.0") == 30_000

    def test_encoding_is_monotonic_where_string_compare_is_not(self):
        # "2.10.0" < "2.2.0" lexicographically, but 2.10.0 > 2.9.0 semantically.
        assert to_version_int("2.10.0") > to_version_int("2.9.0")
        assert to_version_int("2.10.0") > to_version_int("2.2.0")

    def test_invalid_version_raises(self):
        with pytest.raises(VersionParseError):
            to_version_int("not-a-version")
        with pytest.raises(VersionParseError):
            parse_version("")


class TestComparison:
    def test_semantic_not_lexicographic(self):
        assert compare_versions("2.10.0", "2.2.0") == 1
        assert compare_versions("2.2.0", "2.10.0") == -1

    def test_equal_versions(self):
        assert compare_versions("1.2.3", "1.2.3") == 0

    def test_prerelease_orders_before_release(self):
        assert compare_versions("2.0.0rc1", "2.0.0") == -1


class TestBoundsCheck:
    def test_target_is_inclusive(self):
        assert is_within_bounds("2.5.0", "2.2.0", "2.5.0") is True

    def test_current_is_exclusive(self):
        assert is_within_bounds("2.2.0", "2.2.0", "2.5.0") is False

    def test_above_target_is_excluded(self):
        assert is_within_bounds("2.6.0", "2.2.0", "2.5.0") is False

    def test_below_current_is_excluded(self):
        assert is_within_bounds("2.1.0", "2.2.0", "2.5.0") is False


class TestMinimalSafeTarget:
    def test_picks_smallest_fix_above_current(self):
        assert minimal_safe_target("2.2.0", ["2.5.0", "2.4.0", "3.0.0"]) == "2.4.0"

    def test_skips_prerelease_fixes(self):
        assert minimal_safe_target("1.0.0", ["1.1.0rc1", "1.2.0"]) == "1.2.0"

    def test_prerelease_only_fixes_return_none(self):
        assert minimal_safe_target("1.0.0", ["1.1.0rc1", "1.1.0b2"]) is None

    def test_no_fixes_return_none(self):
        assert minimal_safe_target("1.0.0", []) is None

    def test_fixes_at_or_below_current_return_none(self):
        assert minimal_safe_target("2.5.0", ["2.0.0", "2.5.0"]) is None

    def test_invalid_fix_entries_are_skipped(self):
        assert minimal_safe_target("1.0.0", ["garbage", "1.1.0"]) == "1.1.0"

    def test_invalid_current_version_raises(self):
        with pytest.raises(VersionParseError):
            minimal_safe_target("oops", ["1.1.0"])


class TestMinimalTargetForAll:
    def test_takes_max_of_per_vuln_minimums(self):
        # CVE-A fixed in 2.1.0, CVE-B in 2.3.0 -> must reach 2.3.0 to fix both.
        assert minimal_target_for_all("2.0.0", [["2.1.0"], ["2.3.0", "3.0.0"]]) == "2.3.0"

    def test_any_unfixable_cve_means_no_target(self):
        assert minimal_target_for_all("2.0.0", [["2.1.0"], []]) is None

    def test_skips_prerelease_and_invalid_fixes_per_vuln(self):
        result = minimal_target_for_all(
            "1.0.0", [["1.1.0rc1", "garbage", "1.2.0"], ["1.1.0"]]
        )
        assert result == "1.2.0"

    def test_empty_vuln_list_returns_none(self):
        assert minimal_target_for_all("1.0.0", []) is None

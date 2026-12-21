"""Live smoke test against real api.osv.dev.

Deselected by default (see pytest.ini). Run explicitly with:
    pytest -m live
"""

import httpx
import pytest

from depguard.adapters.osv_client import OSVClient
from depguard.core.models import DependencySpec

pytestmark = pytest.mark.live


class NullCache:
    """CachePort double that never stores anything."""

    async def get(self, key):
        return None

    async def set(self, key, value, ttl_seconds=3600):
        pass


async def test_urllib3_1_24_has_known_cves():
    async with httpx.AsyncClient(timeout=20.0) as http:
        client = OSVClient(NullCache(), client=http)
        vulns = await client.get_vulnerabilities(
            [DependencySpec(name="urllib3", current_version="1.24.0", is_pinned=True)]
        )

    assert vulns, "expected at least one known CVE for urllib3 1.24.0"
    assert all(v.vuln_id for v in vulns)
    # urllib3 1.24.x CVEs have released fixes; at least one vuln should carry them
    assert any(v.fixed_versions for v in vulns)

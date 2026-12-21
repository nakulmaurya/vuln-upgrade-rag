"""Architectural test: core/ must contain zero I/O imports (DESIGN.md section 2)."""

import re
from pathlib import Path

import depguard.core

BANNED_ROOTS = {
    "httpx",
    "redis",
    "qdrant_client",
    "onnxruntime",
    "aiohttp",
    "urllib",
    "urllib3",
    "socket",
    "http",
    "os",
    "asyncio",
}

_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z0-9_.]+)", re.MULTILINE)


def test_core_modules_have_no_io_imports():
    core_dir = Path(depguard.core.__file__).resolve().parent
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files, "core package files not found"

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        for match in _IMPORT_RE.finditer(source):
            root = match.group(1).split(".")[0]
            assert root not in BANNED_ROOTS, (
                f"{path.name} imports banned I/O module '{root}'"
            )

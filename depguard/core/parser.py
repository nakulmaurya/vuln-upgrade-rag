"""Manifest parsers: requirements.txt and pyproject.toml -> DependencySpec tuples.

Pure text-in / data-out. No file or network I/O happens here.

Parsing rules (per DESIGN.md):
- Comments (full-line and inline) are stripped.
- ``--hash=`` tokens and other pip options are ignored.
- Exact pins (``==`` / ``===``) become ``is_pinned=True`` dependencies.
- Unpinned / range specifiers are kept with ``is_pinned=False``, a
  best-effort lower-bound ``current_version``, and a warning.
- URL / VCS (git) dependencies, editable installs, and include directives
  (``-r`` / ``-c``) cannot be resolved deterministically: skipped with a warning.
- Environment markers are stripped.
- Package names are normalized per PEP 503 (``FastAPI`` -> ``fastapi``).
- Duplicate package entries are ignored after the first occurrence (with a warning).
"""

from __future__ import annotations

import re
import tomllib

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from depguard.core.models import DependencySpec, ParsedManifest

_COMMENT_RE = re.compile(r"(^|\s)#.*$")
_INCLUDE_OPTIONS = {"-r", "--requirement", "-c", "--constraint"}
_EDITABLE_OPTIONS = {"-e", "--editable"}


def normalize_name(name: str) -> str:
    """PEP 503 name normalization: FastAPI / flask_restful -> fastapi / flask-restful."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_valid_version(candidate: str) -> bool:
    try:
        Version(candidate)
        return True
    except InvalidVersion:
        return False


def _best_lower_bound(bounds: list[str]) -> str:
    """Highest valid lower bound among candidates, or "" when none parse."""
    valid = [Version(b) for b in bounds if _is_valid_version(b)]
    return str(max(valid)) if valid else ""


def _parse_pep508(raw: str) -> tuple[DependencySpec | None, list[str]]:
    """Parse one PEP 508 requirement line into a DependencySpec (or warnings)."""
    line = _COMMENT_RE.sub("", raw).strip()
    if not line:
        return None, []

    tokens = line.split()
    first = tokens[0]
    if first in _INCLUDE_OPTIONS:
        return None, [f"include directive not resolved, skipped: '{line}'"]
    if first in _EDITABLE_OPTIONS:
        return None, [f"editable dependency skipped (version unknown): '{line}'"]
    if first.startswith("-"):
        return None, []  # other pip options (--index-url, --find-links, ...): config only

    tokens = [t for t in tokens if not t.startswith("--")]
    line = " ".join(tokens).strip()
    if not line:
        return None, []

    try:
        req = Requirement(line)
    except InvalidRequirement:
        return None, [f"unparseable requirement line: '{line}'"]

    name = normalize_name(req.name)

    if req.url:
        return None, [f"URL/VCS dependency skipped (version unknown): '{name}'"]

    exact: str | None = None
    lower_bounds: list[str] = []
    for spec in req.specifier:
        if spec.operator in ("==", "==="):
            if spec.version.endswith(".*"):
                lower_bounds.append(spec.version[:-2])
            else:
                exact = spec.version
        elif spec.operator in (">=", "~="):
            lower_bounds.append(spec.version)

    if exact is not None:
        if not _is_valid_version(exact):
            return None, [f"invalid pinned version '{exact}' for '{name}'"]
        return DependencySpec(name=name, current_version=exact, is_pinned=True), []

    bound = _best_lower_bound(lower_bounds)
    detail = f", assuming >= {bound}" if bound else ""
    warning = f"'{name}' is not pinned to an exact version{detail}"
    return DependencySpec(name=name, current_version=bound, is_pinned=False), [warning]


def _collect(
    deps: list[DependencySpec],
    seen: set[str],
    dep: DependencySpec | None,
    warnings: list[str],
    line_warnings: list[str],
) -> None:
    warnings.extend(line_warnings)
    if dep is None:
        return
    if dep.name in seen:
        warnings.append(f"duplicate dependency '{dep.name}' ignored")
        return
    seen.add(dep.name)
    deps.append(dep)


def parse_requirements(content: str) -> ParsedManifest:
    """Parse requirements.txt text into dependencies and warnings."""
    deps: list[DependencySpec] = []
    warnings: list[str] = []
    seen: set[str] = set()

    joined = content.replace("\\\n", " ")
    for raw_line in joined.splitlines():
        dep, line_warnings = _parse_pep508(raw_line)
        _collect(deps, seen, dep, warnings, line_warnings)

    return ParsedManifest(dependencies=deps, warnings=warnings)


def _poetry_dependency(name: str, spec: object) -> tuple[DependencySpec | None, list[str]]:
    """Convert one [tool.poetry.dependencies] entry into a DependencySpec."""
    norm = normalize_name(name)

    if isinstance(spec, dict):
        if any(key in spec for key in ("git", "path", "url", "file")):
            return None, [f"URL/VCS dependency skipped (version unknown): '{norm}'"]
        version = str(spec.get("version", "")).strip()
    elif isinstance(spec, str):
        version = spec.strip()
    else:
        return None, [f"unsupported poetry constraint for '{norm}'"]

    if version in ("", "*"):
        return (
            DependencySpec(name=norm, current_version="", is_pinned=False),
            [f"'{norm}' is not pinned to an exact version"],
        )

    if version[0] in ("^", "~"):
        bound = version.lstrip("^~=")
        if not _is_valid_version(bound):
            return None, [f"unparseable poetry constraint '{version}' for '{norm}'"]
        return (
            DependencySpec(name=norm, current_version=bound, is_pinned=False),
            [f"'{norm}' is not pinned to an exact version, assuming >= {bound}"],
        )

    if any(op in version for op in (">", "<", "=", "!")):
        try:
            specs = SpecifierSet(version)
        except InvalidSpecifier:
            return None, [f"unparseable poetry constraint '{version}' for '{norm}'"]
        bounds = [s.version for s in specs if s.operator in (">=", "~=")]
        bound = _best_lower_bound(bounds)
        return (
            DependencySpec(name=norm, current_version=bound, is_pinned=False),
            [f"'{norm}' is not pinned to an exact version, assuming >= {bound}"],
        )

    if _is_valid_version(version):
        return DependencySpec(name=norm, current_version=version, is_pinned=True), []

    return None, [f"unparseable poetry constraint '{version}' for '{norm}'"]


def parse_pyproject(content: str) -> ParsedManifest:
    """Parse pyproject.toml text (PEP 621 [project] and [tool.poetry]) into dependencies."""
    try:
        data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid pyproject.toml: {exc}") from exc

    deps: list[DependencySpec] = []
    warnings: list[str] = []
    seen: set[str] = set()

    project = data.get("project") or {}
    for raw in project.get("dependencies") or []:
        dep, line_warnings = _parse_pep508(str(raw))
        _collect(deps, seen, dep, warnings, line_warnings)

    poetry = (data.get("tool") or {}).get("poetry") or {}
    for raw_name, spec in (poetry.get("dependencies") or {}).items():
        if str(raw_name).strip().lower() == "python":
            continue
        dep, line_warnings = _poetry_dependency(str(raw_name), spec)
        _collect(deps, seen, dep, warnings, line_warnings)

    return ParsedManifest(dependencies=deps, warnings=warnings)


def parse_manifest(filename: str, content: str) -> ParsedManifest:
    """Dispatch on filename: pyproject.toml -> TOML parser, otherwise requirements."""
    if filename.lower().endswith("pyproject.toml"):
        return parse_pyproject(content)
    return parse_requirements(content)

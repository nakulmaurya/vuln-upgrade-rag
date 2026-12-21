"""Unit tests for core/parser.py: requirements.txt & pyproject.toml edge cases."""

import pytest

from depguard.core.parser import parse_manifest, parse_pyproject, parse_requirements


class TestRequirementsParsing:
    def test_simple_pins(self):
        manifest = parse_requirements("fastapi==0.115.0\npydantic==2.5.0\n")
        assert len(manifest.dependencies) == 2
        assert manifest.warnings == []
        fastapi = manifest.dependencies[0]
        assert fastapi.name == "fastapi"
        assert fastapi.current_version == "0.115.0"
        assert fastapi.is_pinned is True

    def test_comments_and_blank_lines_are_stripped(self):
        manifest = parse_requirements(
            "# top-level comment\n\nrequests==2.31.0  # pinned by CI\n"
        )
        assert len(manifest.dependencies) == 1
        assert manifest.dependencies[0].name == "requests"
        assert manifest.warnings == []

    def test_extras_are_stripped(self):
        manifest = parse_requirements("uvicorn[standard]==0.30.0\n")
        dep = manifest.dependencies[0]
        assert dep.name == "uvicorn"
        assert dep.current_version == "0.30.0"
        assert dep.is_pinned is True

    def test_bare_unpinned_package_flagged(self):
        manifest = parse_requirements("requests\n")
        assert len(manifest.dependencies) == 1
        dep = manifest.dependencies[0]
        assert dep.is_pinned is False
        assert dep.current_version == ""
        assert len(manifest.warnings) == 1
        assert "not pinned" in manifest.warnings[0]

    def test_range_specifier_gets_lower_bound(self):
        manifest = parse_requirements("django>=4.2\n")
        dep = manifest.dependencies[0]
        assert dep.is_pinned is False
        assert dep.current_version == "4.2"
        assert any("not pinned" in w for w in manifest.warnings)

    def test_compatible_release_specifier(self):
        manifest = parse_requirements("flask~=3.0\n")
        dep = manifest.dependencies[0]
        assert dep.is_pinned is False
        assert dep.current_version == "3.0"

    def test_prefix_pin_is_not_exact(self):
        manifest = parse_requirements("urllib3==2.0.*\n")
        dep = manifest.dependencies[0]
        assert dep.is_pinned is False
        assert dep.current_version == "2.0"

    def test_bare_git_url_is_skipped_with_warning(self):
        manifest = parse_requirements("git+https://github.com/psf/requests.git\n")
        assert manifest.dependencies == []
        assert len(manifest.warnings) == 1

    def test_named_url_dependency_is_skipped_with_warning(self):
        manifest = parse_requirements("mypkg @ git+https://github.com/org/repo.git\n")
        assert manifest.dependencies == []
        assert any("URL/VCS" in w for w in manifest.warnings)

    def test_editable_install_is_skipped_with_warning(self):
        manifest = parse_requirements("-e git+https://github.com/org/repo.git#egg=mypkg\n")
        assert manifest.dependencies == []
        assert any("editable" in w for w in manifest.warnings)

    def test_include_directive_is_skipped_with_warning(self):
        manifest = parse_requirements("-r base.txt\n")
        assert manifest.dependencies == []
        assert any("include directive" in w for w in manifest.warnings)

    def test_hash_tokens_are_ignored(self):
        manifest = parse_requirements("httpx==0.25.0 --hash=sha256:abcdef123\n")
        assert len(manifest.dependencies) == 1
        assert manifest.dependencies[0].name == "httpx"
        assert manifest.warnings == []

    def test_backslash_line_continuation(self):
        manifest = parse_requirements("requests==2.31.0 \\\n    --hash=sha256:deadbeef\n")
        assert len(manifest.dependencies) == 1
        assert manifest.dependencies[0].current_version == "2.31.0"
        assert manifest.warnings == []

    def test_environment_marker_is_stripped(self):
        manifest = parse_requirements("jinja2==3.1.2 ; python_version >= '3.11'\n")
        dep = manifest.dependencies[0]
        assert dep.name == "jinja2"
        assert dep.current_version == "3.1.2"
        assert dep.is_pinned is True

    def test_names_are_pep503_normalized(self):
        manifest = parse_requirements("FastAPI==0.115.0\npython_dateutils==1.0\n")
        assert [d.name for d in manifest.dependencies] == ["fastapi", "python-dateutils"]

    def test_unparseable_line_produces_warning(self):
        manifest = parse_requirements("this is not a requirement!\n")
        assert manifest.dependencies == []
        assert any("unparseable" in w for w in manifest.warnings)

    def test_duplicate_dependency_ignored_after_first(self):
        manifest = parse_requirements("requests==2.31.0\nrequests==2.32.0\n")
        assert len(manifest.dependencies) == 1
        assert manifest.dependencies[0].current_version == "2.31.0"
        assert any("duplicate" in w for w in manifest.warnings)

    def test_empty_content(self):
        manifest = parse_requirements("")
        assert manifest.dependencies == []
        assert manifest.warnings == []

    def test_index_url_option_is_silently_ignored(self):
        manifest = parse_requirements("--index-url https://pypi.example.com/simple\nrequests==2.31.0\n")
        assert len(manifest.dependencies) == 1
        assert manifest.warnings == []


class TestPyprojectParsing:
    def test_pep621_project_dependencies(self):
        content = """
[project]
name = "demo"
dependencies = [
    "fastapi==0.115.0",
    "uvicorn[standard]>=0.30.0",
    "pydantic==2.5.0 ; python_version >= '3.11'",
]
"""
        manifest = parse_pyproject(content)
        assert len(manifest.dependencies) == 3
        fastapi = manifest.dependencies[0]
        assert (fastapi.name, fastapi.current_version, fastapi.is_pinned) == (
            "fastapi",
            "0.115.0",
            True,
        )
        uvicorn = manifest.dependencies[1]
        assert (uvicorn.current_version, uvicorn.is_pinned) == ("0.30.0", False)
        pydantic = manifest.dependencies[2]
        assert (pydantic.current_version, pydantic.is_pinned) == ("2.5.0", True)
        assert len(manifest.warnings) == 1

    def test_poetry_dependencies(self):
        content = """
[tool.poetry.dependencies]
python = "^3.11"
requests = "^2.28"
flask = "3.0.0"
numpy = {version = "1.26.0"}
httpx = {version = ">=0.25.0", extras = ["http2"]}
"""
        manifest = parse_pyproject(content)
        by_name = {d.name: d for d in manifest.dependencies}
        assert "python" not in by_name
        assert len(manifest.dependencies) == 4
        assert (by_name["requests"].current_version, by_name["requests"].is_pinned) == (
            "2.28",
            False,
        )
        assert (by_name["flask"].current_version, by_name["flask"].is_pinned) == (
            "3.0.0",
            True,
        )
        assert (by_name["numpy"].current_version, by_name["numpy"].is_pinned) == (
            "1.26.0",
            True,
        )
        assert (by_name["httpx"].current_version, by_name["httpx"].is_pinned) == (
            "0.25.0",
            False,
        )
        assert len(manifest.warnings) == 2

    def test_poetry_git_dependency_skipped(self):
        content = """
[tool.poetry.dependencies]
mypkg = {git = "https://github.com/org/repo.git"}
"""
        manifest = parse_pyproject(content)
        assert manifest.dependencies == []
        assert any("URL/VCS" in w for w in manifest.warnings)

    def test_invalid_toml_raises_value_error(self):
        with pytest.raises(ValueError, match="invalid pyproject.toml"):
            parse_pyproject("[project\ndependencies = [")

    def test_parse_manifest_dispatches_on_filename(self):
        toml = "[project]\ndependencies = [\"fastapi==0.115.0\"]\n"
        result = parse_manifest("pyproject.toml", toml)
        assert result.dependencies[0].name == "fastapi"

        result = parse_manifest("requirements.txt", "fastapi==0.115.0\n")
        assert result.dependencies[0].name == "fastapi"

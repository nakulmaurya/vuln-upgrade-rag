"""Tests for the curated package registry (packages.json + loader)."""

import pytest

from depguard.ingestion.packages import PackageEntry, find_package, load_packages


def test_registry_loads_and_is_large():
    packages = load_packages()
    assert len(packages) >= 130, "registry should span all major prod domains"


def test_all_entries_are_valid_and_unique():
    packages = load_packages()
    names = [entry.name for entry in packages]
    assert len(names) == len(set(names)), "no duplicate package names"
    assert all(isinstance(entry.repo, str) and "/" in entry.repo for entry in packages)


def test_names_are_pep503_normalized():
    for entry in load_packages():
        assert entry.name == entry.name.lower()
        assert "_" not in entry.name and entry.name == entry.name.strip()


def test_key_packages_present_across_domains():
    by_name = {entry.name: entry for entry in load_packages()}
    expected = {
        "fastapi": "fastapi/fastapi",
        "pydantic": "pydantic/pydantic",
        "django": "django/django",
        "numpy": "numpy/numpy",
        "boto3": "boto/boto3",
        "ansible": "ansible/ansible",
        "transformers": "huggingface/transformers",
        "pytest": "pytest-dev/pytest",
    }
    for name, repo in expected.items():
        assert by_name[name].repo == repo


def test_every_entry_has_a_domain():
    assert all(entry.domain for entry in load_packages())


def test_find_package_is_case_insensitive():
    entry = find_package("FastAPI")
    assert entry is not None and entry.name == "fastapi"
    assert find_package("PYTHON_DOTENV").name == "python-dotenv"
    assert find_package("totally-unknown-pkg") is None


def test_invalid_entries_are_rejected():
    with pytest.raises(ValueError, match="normalized"):
        PackageEntry(name="FastAPI", repo="fastapi/fastapi")
    with pytest.raises(ValueError, match="owner/repo"):
        PackageEntry(name="fastapi", repo="fastapi")

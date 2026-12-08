"""Packaging, docs, and the privacy boundary for this repository."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "hf_verify"

ALLOW = {
    "__future__",
    "argparse",
    "collections",
    "dataclasses",
    "hashlib",
    "json",
    "os",
    "pathlib",
    "re",
    "stat",
    "sys",
    "tempfile",
    "typing",
    "urllib",
    "hf_verify",
}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AIRLOCK = "https://github.com/Deconstruct2021/model-airlock"
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "dist", "build", ".eggs"}


def test_runtime_imports_stay_in_the_standard_library() -> None:
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".", 1)[0]
                assert top in ALLOW, f"{path.name} imports {name}"


def test_package_metadata_and_workflow() -> None:
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "hf-verify"' in project
    assert 'version = "0.1.0"' in project
    assert 'requires-python = ">=3.10"' in project
    assert "dependencies = []" in project
    assert 'dev = ["pytest>=7"]' in project
    assert 'hf-verify = "hf_verify.cli:main"' in project

    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "contents: read" in workflow
    assert "ubuntu-latest" in workflow
    assert "windows-latest" in workflow
    assert "macos-latest" in workflow
    assert '"3.10"' in workflow
    assert '"3.12"' in workflow
    assert "pytest" in workflow

    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Deconstruct" in license_text
    assert "MIT License" in license_text

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert AIRLOCK in readme
    assert "size-only" in readme
    assert "HF_TOKEN" in readme
    assert "not" in readme.lower() and "safe" in readme.lower()
    assert "pytest" in contributing


def test_repository_does_not_carry_personal_data() -> None:
    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        text = path.read_text(encoding="utf-8")
        stripped = text.replace(AIRLOCK, "")
        problems = []
        # Needles are split so this file does not contain the strings it searches for.
        username = "Deconstruct" + "2021"
        home = "/home" + "/"
        users = "/Users" + "/"
        windows_users = "C:" + "\\Users"
        if username in stripped:
            problems.append("username")
        if EMAIL.search(stripped):
            problems.append("email")
        if home in text or users in text or windows_users in text:
            problems.append("personal path")
        if problems:
            offenders.append(f"{path.relative_to(ROOT)}: {', '.join(problems)}")
    assert offenders == []


def test_source_does_not_download_model_files() -> None:
    text = "\n".join(path.read_text(encoding="utf-8") for path in SRC.rglob("*.py"))
    assert "/resolve/" not in text
    assert "hf_hub_download" not in text
    assert "snapshot_download" not in text

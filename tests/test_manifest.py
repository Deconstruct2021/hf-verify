"""Manifest files are the offline file list."""

import json
from pathlib import Path

import pytest

from hf_verify.errors import UsageError
from hf_verify.manifest import dump_manifest, load_manifest
from hf_verify.records import Listing, RemoteFile
from tests.support import COMMIT


def _listing() -> Listing:
    return Listing(
        repo_id="example/model-name",
        revision="main",
        commit=COMMIT,
        files=(
            RemoteFile("model.safetensors", 4, "ab" * 32),
            RemoteFile("config.json", 2, None),
        ),
    )


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    dump_manifest(_listing(), path)
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    loaded = load_manifest(path)
    assert loaded.repo_id == "example/model-name"
    assert loaded.revision == "main"
    assert loaded.commit == COMMIT
    assert [item.path for item in loaded.files] == ["config.json", "model.safetensors"]
    assert loaded.files[0].sha256 is None
    assert loaded.files[1].sha256 == "ab" * 32
    assert "sha256" in json.loads(text)["files"][0]
    assert list(tmp_path.glob(".hf-verify-*")) == []


def test_rejects_bad_manifests(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(UsageError, match="not valid JSON"):
        load_manifest(path)

    def write(payload: object) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")

    base = {
        "format": "hf-verify-manifest",
        "version": 1,
        "repo_id": "example/model-name",
        "revision": "main",
        "commit": COMMIT,
        "files": [{"path": "config.json", "size": 1, "sha256": None}],
    }
    write({**base, "version": 2})
    with pytest.raises(UsageError, match="version 1"):
        load_manifest(path)

    write({**base, "files": [{"path": "../config.json", "size": 1, "sha256": None}]})
    with pytest.raises(UsageError, match="bad path"):
        load_manifest(path)

    write({**base, "token": "test-token-value"})
    with pytest.raises(UsageError, match="unknown field"):
        load_manifest(path)

    write({**base, "files": [{"path": "config.json", "size": 1, "sha256": None}, {"path": "config.json", "size": 1, "sha256": None}]})
    with pytest.raises(UsageError, match="repeats a path"):
        load_manifest(path)

    write({**base, "files": [{"path": "config.json", "size": 1, "sha256": "zz"}]})
    with pytest.raises(UsageError, match="sha256"):
        load_manifest(path)


def test_refuses_symlink_output_and_missing_parent(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    with pytest.raises(UsageError, match="symlink"):
        dump_manifest(_listing(), link)
    assert not target.exists()

    with pytest.raises(UsageError, match="directory does not exist"):
        dump_manifest(_listing(), tmp_path / "missing" / "manifest.json")


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="not a file"):
        load_manifest(tmp_path / "missing.json")

"""huggingface_hub cache paths."""

from pathlib import Path

import pytest

from hf_verify.cache_layout import repo_id_from_cache_dirname, resolve_layout
from hf_verify.errors import UsageError
from tests.support import COMMIT, OTHER_COMMIT, write_files


def test_cache_dirname_round_trip() -> None:
    assert repo_id_from_cache_dirname("models--example--model-name") == "example/model-name"
    assert repo_id_from_cache_dirname("models--example-org--my-model") == "example-org/my-model"
    assert repo_id_from_cache_dirname("models--model-name") == "model-name"
    assert repo_id_from_cache_dirname("datasets--example--name") is None
    assert repo_id_from_cache_dirname("models--example--my--model") is None
    assert repo_id_from_cache_dirname("models--") is None


def _cache(root: Path, commit: str, files: dict[str, bytes], ref: str = "main") -> Path:
    repo = root / "models--example--model-name"
    snapshot = repo / "snapshots" / commit
    write_files(snapshot, files)
    write_files(repo / "blobs", {"deadbeef": b"blob-bytes-are-not-model-paths"})
    refs = repo / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / ref).write_text(commit + "\n", encoding="utf-8")
    return repo


def test_snapshot_folder_detects_repo_and_revision(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    layout = resolve_layout(repo / "snapshots" / COMMIT)
    assert layout.repo_id == "example/model-name"
    assert layout.snapshot_revision == COMMIT
    assert layout.path_prefix == ""
    assert layout.scan_root == (repo / "snapshots" / COMMIT).resolve()


def test_nested_snapshot_folder_sets_a_prefix(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"onnx/model.onnx": b"onnx"})
    layout = resolve_layout(repo / "snapshots" / COMMIT / "onnx")
    assert layout.repo_id == "example/model-name"
    assert layout.snapshot_revision == COMMIT
    assert layout.path_prefix == "onnx"
    assert layout.scan_root == (repo / "snapshots" / COMMIT / "onnx").resolve()


def test_cache_root_uses_refs_main(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    layout = resolve_layout(repo)
    assert layout.scan_root == (repo / "snapshots" / COMMIT).resolve()
    assert layout.snapshot_revision == COMMIT
    assert layout.repo_id == "example/model-name"


def test_revision_flag_selects_a_ref(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    other = repo / "snapshots" / OTHER_COMMIT
    write_files(other, {"config.json": b"{}"})
    (repo / "refs" / "dev").write_text(OTHER_COMMIT + "\n", encoding="utf-8")
    layout = resolve_layout(repo, revision="dev")
    assert layout.scan_root == other.resolve()
    assert layout.snapshot_revision == OTHER_COMMIT


def test_commit_hint_prefers_that_snapshot(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    other = repo / "snapshots" / OTHER_COMMIT
    write_files(other, {"config.json": b"{}"})
    layout = resolve_layout(repo, revision="main", commit=OTHER_COMMIT)
    assert layout.scan_root == other.resolve()


def test_multiple_snapshots_need_a_revision(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    # Remove the ref so the sole signal is the number of snapshot directories.
    (repo / "refs" / "main").unlink()
    write_files(repo / "snapshots" / OTHER_COMMIT, {"config.json": b"{}"})
    with pytest.raises(UsageError, match="more than one snapshot"):
        resolve_layout(repo)


def test_sole_snapshot_is_used_without_a_ref(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    (repo / "refs" / "main").unlink()
    layout = resolve_layout(repo)
    assert layout.snapshot_revision == COMMIT


def test_metadata_dirs_are_rejected(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    with pytest.raises(UsageError, match="cache metadata"):
        resolve_layout(repo / "blobs")
    with pytest.raises(UsageError, match="cache metadata"):
        resolve_layout(repo / "refs")


def test_plain_folder_has_no_repo(tmp_path: Path) -> None:
    folder = tmp_path / "download"
    write_files(folder, {"config.json": b"{}"})
    layout = resolve_layout(folder)
    assert layout.repo_id is None
    assert layout.snapshot_revision is None
    assert layout.scan_root == folder.resolve()


def test_flat_directory_named_like_a_cache_still_yields_the_repo_id(tmp_path: Path) -> None:
    folder = tmp_path / "models--example--model-name"
    write_files(folder, {"config.json": b"{}"})
    layout = resolve_layout(folder)
    assert layout.repo_id == "example/model-name"
    assert layout.scan_root == folder.resolve()
    assert layout.snapshot_revision is None


def test_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="does not exist"):
        resolve_layout(tmp_path / "missing")


def test_bad_ref_file(tmp_path: Path) -> None:
    repo = _cache(tmp_path, COMMIT, {"config.json": b"{}"})
    (repo / "refs" / "main").write_text("not-a-commit\n", encoding="utf-8")
    with pytest.raises(UsageError, match="commit hash"):
        resolve_layout(repo)

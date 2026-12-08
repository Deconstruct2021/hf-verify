"""Local files compared with an expected list. Nothing is downloaded."""

import os
from pathlib import Path

import pytest

from hf_verify.compare import compare_files
from hf_verify.errors import CheckError, HubError
from hf_verify.records import RemoteFile
from tests.support import digest, write_files


def _statuses(results: list) -> dict[str, str]:
    return {item.path: item.status for item in results}


def test_match_hash_and_size_only(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    write_files(folder, files)
    expected = [
        RemoteFile("config.json", len(files["config.json"]), None),
        RemoteFile("model.safetensors", len(files["model.safetensors"]), digest(files["model.safetensors"])),
    ]
    results = compare_files(expected, folder, "")
    assert _statuses(results) == {"config.json": "ok", "model.safetensors": "ok"}
    by_path = {item.path: item for item in results}
    assert by_path["config.json"].check == "size-only"
    assert by_path["config.json"].actual_sha256 is None
    assert by_path["model.safetensors"].check == "sha256"
    assert by_path["model.safetensors"].actual_sha256 == digest(files["model.safetensors"])


def test_size_mismatch_is_not_hashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    write_files(folder, {"partial.bin": b"hi"})

    def fail_hash(*args: object, **kwargs: object) -> None:
        raise AssertionError("size mismatches must not be hashed")

    monkeypatch.setattr("hf_verify.compare.sha256_file", fail_hash)
    results = compare_files([RemoteFile("partial.bin", 100, "ab" * 32)], folder, "")
    assert results[0].status == "size-mismatch"
    assert results[0].actual_sha256 is None


def test_missing_extra_size_and_hash(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    payload = b"hello"
    write_files(folder, {"partial.bin": b"hi", "corrupt.bin": payload, "notes.txt": b"local-only"})
    expected = [
        RemoteFile("partial.bin", 100, "ab" * 32),
        RemoteFile("corrupt.bin", len(payload), "cd" * 32),
        RemoteFile("missing.json", 3, None),
    ]
    results = compare_files(expected, folder, "")
    assert _statuses(results) == {
        "partial.bin": "size-mismatch",
        "corrupt.bin": "hash-mismatch",
        "missing.json": "missing",
        "notes.txt": "extra",
    }
    corrupt = next(item for item in results if item.path == "corrupt.bin")
    assert corrupt.actual_sha256 == digest(payload)
    assert corrupt.expected_sha256 == "cd" * 32
    assert str(folder) not in corrupt.actual_sha256


def test_lfs_pointer_is_called_out(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abcd\nsize 999\n"
    write_files(folder, {"model.safetensors": pointer})
    results = compare_files([RemoteFile("model.safetensors", 999, "ab" * 32)], folder, "")
    assert results[0].status == "size-mismatch"
    assert results[0].note is not None
    assert "Git LFS pointer" in results[0].note


def test_download_metadata_is_not_an_extra_file(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    write_files(
        folder,
        {
            "config.json": b"{}",
            ".cache/huggingface/download/config.json.metadata": b"not-a-model-file",
        },
    )
    results = compare_files([RemoteFile("config.json", 2, None)], folder, "")
    assert _statuses(results) == {"config.json": "ok"}


def test_unicode_filename(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    name = "caf\u00e9.txt"
    write_files(folder, {name: "caf\u00e9".encode("utf-8")})
    results = compare_files([RemoteFile(name, len("caf\u00e9".encode("utf-8")), None)], folder, "")
    assert results[0].path == name
    assert results[0].status == "ok"
    assert results[0].check == "size-only"
    assert str(folder) not in results[0].path


def test_prefix_limits_the_expected_list(tmp_path: Path) -> None:
    folder = tmp_path / "onnx"
    write_files(folder, {"model.onnx": b"onnx"})
    expected = [
        RemoteFile("config.json", 2, None),
        RemoteFile("onnx/model.onnx", 4, digest(b"onnx")),
    ]
    results = compare_files(expected, folder, "onnx")
    assert _statuses(results) == {"onnx/model.onnx": "ok"}


def test_does_not_follow_a_directory_symlink(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    outside = tmp_path / "outside-secret-dir"
    write_files(folder, {"config.json": b"{}"})
    write_files(outside, {"secret.txt": b"secret-bytes"})
    link = folder / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    results = compare_files([RemoteFile("config.json", 2, None)], folder, "")
    assert _statuses(results) == {"config.json": "ok"}
    assert all("secret" not in item.path for item in results)


def test_file_symlink_is_hashed_without_recording_the_target(tmp_path: Path) -> None:
    folder = tmp_path / "snapshot"
    blob = tmp_path / "outside-blob-name"
    data = b"weights"
    blob.write_bytes(data)
    folder.mkdir()
    link = folder / "model.safetensors"
    try:
        link.symlink_to(blob)
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    results = compare_files([RemoteFile("model.safetensors", len(data), digest(data))], folder, "")
    assert results[0].status == "ok"
    rendered = " ".join(str(item) for item in results)
    assert "outside-blob-name" not in rendered


def test_broken_symlink_is_unreadable(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    link = folder / "model.safetensors"
    try:
        link.symlink_to(tmp_path / "missing-target")
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    results = compare_files([RemoteFile("model.safetensors", 4, "ab" * 32)], folder, "")
    assert results[0].status == "unreadable"
    assert str(tmp_path) not in (results[0].note or "")


def test_hash_oserror_stays_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    write_files(folder, {"model.safetensors": b"weights"})

    def boom(path: Path, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("hf_verify.compare.sha256_file", boom)
    results = compare_files(
        [RemoteFile("model.safetensors", 7, digest(b"weights"))],
        folder,
        "",
    )
    assert results[0].status == "unreadable"
    assert results[0].note == "Permission denied"
    assert str(folder) not in (results[0].note or "")


def test_duplicate_expected_path(tmp_path: Path) -> None:
    with pytest.raises(HubError, match="repeated a path"):
        compare_files(
            [RemoteFile("config.json", 1, None), RemoteFile("config.json", 1, None)],
            tmp_path,
            "",
        )


def test_unreadable_directory_fails_the_check(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    nested = folder / "nested"
    write_files(nested, {"config.json": b"{}"})
    nested.chmod(0)
    try:
        if os.access(nested, os.R_OK | os.X_OK):
            pytest.skip("directory mode did not remove access")
        with pytest.raises(CheckError):
            compare_files([RemoteFile("nested/config.json", 2, None)], folder, "")
    finally:
        nested.chmod(0o755)

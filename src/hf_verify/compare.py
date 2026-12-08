"""Compare a local folder to an expected Hub file list."""

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from hf_verify.errors import CheckError, HubError
from hf_verify.hashing import sha256_file
from hf_verify.paths import clean_repo_path
from hf_verify.progress import Progress
from hf_verify.records import FileResult, RemoteFile

_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
_POINTER_READ = len(_POINTER_PREFIX)


@dataclass
class _Local:
    abs_path: Path | None
    size: int | None
    error: str | None


def compare_files(
    expected: Sequence[RemoteFile],
    scan_root: Path,
    prefix: str,
    progress: Progress | None = None,
) -> list[FileResult]:
    """Walk scan_root and compare it to expected. Hash only when the size matches."""

    reporter = progress if progress is not None else Progress()
    try:
        return _compare(expected, scan_root, prefix, reporter)
    finally:
        reporter.close()


def _compare(
    expected: Sequence[RemoteFile],
    scan_root: Path,
    prefix: str,
    progress: Progress,
) -> list[FileResult]:
    selected: dict[str, RemoteFile] = {}
    for item in expected:
        if prefix and not (item.path == prefix or item.path.startswith(prefix + "/")):
            continue
        if item.path in selected:
            raise HubError("Hub file list repeated a path.")
        selected[item.path] = item
    local = _list_local(scan_root, prefix)

    paths = sorted(set(selected) | set(local))
    jobs: list[tuple[str, str, RemoteFile | None, _Local | None]] = []
    hash_count = 0
    for path in paths:
        remote = selected.get(path)
        present = local.get(path)
        if present is not None and present.error:
            jobs.append(("unreadable", path, remote, present))
            continue
        if present is None:
            jobs.append(("missing", path, remote, None))
            continue
        if remote is None:
            jobs.append(("extra", path, None, present))
            continue
        if present.size != remote.size:
            jobs.append(("size-mismatch", path, remote, present))
            continue
        if remote.sha256 is None:
            jobs.append(("ok-size", path, remote, present))
            continue
        jobs.append(("hash", path, remote, present))
        hash_count += 1

    progress.plan(hash_count)
    results: list[FileResult] = []
    for kind, path, remote, present in jobs:
        results.append(_finish(kind, path, remote, present, progress))
    results.sort(key=lambda item: item.path)
    return results


def _finish(
    kind: str,
    path: str,
    remote: RemoteFile | None,
    present: _Local | None,
    progress: Progress,
) -> FileResult:
    expected_size = None if remote is None else remote.size
    expected_sha = None if remote is None else remote.sha256
    actual_size = None if present is None else present.size
    if kind == "unreadable":
        note = present.error if present is not None else None
        return FileResult(path, "unreadable", "", expected_size, actual_size, expected_sha, None, note)
    if kind == "missing":
        return FileResult(path, "missing", "", expected_size, None, expected_sha, None, None)
    if kind == "extra":
        return FileResult(path, "extra", "", None, actual_size, None, None, None)
    if kind == "size-mismatch":
        note = _pointer_note(present) if present is not None else None
        return FileResult(path, "size-mismatch", "size", expected_size, actual_size, expected_sha, None, note)
    if kind == "ok-size":
        return FileResult(path, "ok", "size-only", expected_size, actual_size, None, None, None)
    if present is None or present.abs_path is None or remote is None or remote.sha256 is None:
        return FileResult(path, "unreadable", "", expected_size, actual_size, expected_sha, None, "could not read the file")
    try:
        digest, nbytes = sha256_file(
            present.abs_path,
            on_progress=lambda done, total, rel=path: progress.update(rel, done, total),
        )
    except OSError as exc:
        return FileResult(
            path,
            "unreadable",
            "sha256",
            expected_size,
            actual_size,
            expected_sha,
            None,
            exc.strerror or "could not read the file",
        )
    if nbytes != remote.size:
        return FileResult(
            path,
            "size-mismatch",
            "size",
            expected_size,
            nbytes,
            expected_sha,
            None,
            "the size changed while the file was being read",
        )
    if digest != remote.sha256:
        return FileResult(path, "hash-mismatch", "sha256", expected_size, actual_size, expected_sha, digest, None)
    return FileResult(path, "ok", "sha256", expected_size, actual_size, expected_sha, digest, None)


def _pointer_note(present: _Local) -> str | None:
    if present.abs_path is None or present.size is None or present.size >= 4096:
        return None
    try:
        with present.abs_path.open("rb") as handle:
            head = handle.read(_POINTER_READ)
    except OSError:
        return None
    if head == _POINTER_PREFIX:
        return "local file is a Git LFS pointer, not the file contents"
    return None


def _list_local(scan_root: Path, prefix: str) -> dict[str, _Local]:
    root = scan_root.resolve()
    found: dict[str, _Local] = {}

    def onerror(err: OSError) -> None:
        detail = err.strerror or "could not read the local folder"
        raise CheckError(detail) from None

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=onerror):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if not _is_download_cache(root, current / name)]
        for name in filenames:
            abs_path = current / name
            rel = abs_path.relative_to(root).as_posix()
            repo_path = f"{prefix}/{rel}" if prefix else rel
            try:
                clean_repo_path(repo_path)
            except ValueError:
                found[repo_path] = _Local(None, None, "path is not a safe relative path")
                continue
            if repo_path in found:
                found[repo_path] = _Local(abs_path, None, "duplicate path")
                continue
            try:
                info = abs_path.stat()
            except OSError as exc:
                found[repo_path] = _Local(abs_path, None, exc.strerror or "could not stat the file")
                continue
            if not stat.S_ISREG(info.st_mode):
                found[repo_path] = _Local(abs_path, None, "not a regular file")
                continue
            found[repo_path] = _Local(abs_path, info.st_size, None)
    return found


def _is_download_cache(root: Path, directory: Path) -> bool:
    """True for the metadata directory huggingface_hub writes under a local checkout."""

    parts = directory.relative_to(root).parts
    return len(parts) >= 2 and parts[-2] == ".cache" and parts[-1] == "huggingface"

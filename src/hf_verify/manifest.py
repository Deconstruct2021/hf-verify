"""Read and write an offline file list produced by `hf-verify manifest`."""

import json
import os
import tempfile
from pathlib import Path

from hf_verify.errors import UsageError
from hf_verify.paths import clean_commit, clean_repo_path, clean_sha256, parse_size, validate_repo_id, validate_revision
from hf_verify.records import Listing, RemoteFile

FORMAT = "hf-verify-manifest"
VERSION = 1
_MAX_MANIFEST = 32 * 1024 * 1024
_TOP_KEYS = {"format", "version", "repo_id", "revision", "commit", "files"}
_FILE_KEYS = {"path", "size", "sha256"}


def dump_manifest(listing: Listing, path: Path) -> None:
    """Write listing as JSON. The file is replaced only after the write finishes."""

    payload = {
        "format": FORMAT,
        "version": VERSION,
        "repo_id": listing.repo_id,
        "revision": listing.revision,
        "commit": listing.commit,
        "files": [
            {"path": item.path, "size": item.size, "sha256": item.sha256}
            for item in sorted(listing.files, key=lambda item: item.path)
        ],
    }
    text = json.dumps(payload, indent=2) + "\n"
    _atomic_write(path, text)


def load_manifest(path: Path) -> Listing:
    """Load a manifest. This does not use the network."""

    if not path.is_file():
        raise UsageError("manifest is not a file.")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise UsageError(exc.strerror or "could not read the manifest.") from None
    if size > _MAX_MANIFEST:
        raise UsageError("manifest is larger than hf-verify will read.")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UsageError(exc.strerror or "could not read the manifest.") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise UsageError("manifest is not valid JSON.") from None
    if not isinstance(data, dict):
        raise UsageError("manifest is not a JSON object.")
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise UsageError(f"manifest has an unknown field: {sorted(unknown)[0]}.")
    if data.get("format") != FORMAT or data.get("version") != VERSION:
        raise UsageError("manifest format is not hf-verify-manifest version 1.")
    try:
        repo_id = validate_repo_id(data.get("repo_id", ""))
        revision = validate_revision(data.get("revision", ""))
    except UsageError:
        raise
    commit = data.get("commit")
    if commit is not None and clean_commit(commit) is None:
        raise UsageError("manifest commit is not a 40-character hash.")
    commit = clean_commit(commit)
    raw_files = data.get("files")
    if not isinstance(raw_files, list):
        raise UsageError("manifest files field is not a list.")
    files: list[RemoteFile] = []
    seen: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, dict):
            raise UsageError("manifest has a file entry that is not an object.")
        extra = set(entry) - _FILE_KEYS
        if extra:
            raise UsageError(f"manifest file entry has an unknown field: {sorted(extra)[0]}.")
        try:
            rel = clean_repo_path(entry.get("path"))
            file_size = parse_size(entry.get("size"))
            sha256 = clean_sha256(entry.get("sha256")) if "sha256" in entry else None
        except ValueError:
            raise UsageError("manifest has a file entry with a bad path, size, or sha256.") from None
        if rel in seen:
            raise UsageError("manifest repeats a path.")
        seen.add(rel)
        files.append(RemoteFile(path=rel, size=file_size, sha256=sha256))
    files.sort(key=lambda item: item.path)
    return Listing(repo_id=repo_id, revision=revision, commit=commit, files=tuple(files))


def _atomic_write(path: Path, text: str) -> None:
    if path.is_symlink():
        raise UsageError("refusing to write the manifest through a symlink.")
    if path.exists() and not path.is_file():
        raise UsageError("manifest output path is not a file.")
    parent = path.parent
    if not parent.is_dir():
        raise UsageError("manifest output directory does not exist.")
    fd, tmp_name = tempfile.mkstemp(prefix=".hf-verify-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

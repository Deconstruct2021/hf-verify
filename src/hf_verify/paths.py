"""Validators for repo ids, revisions, and repository-relative paths."""

import re

from hf_verify.errors import UsageError

# One path segment of a Hub repo id. Hugging Face ids are namespace/name, or a
# single name. Segments are letters, digits, and . _ -
_SEGMENT = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,95})$")
_REVISION_SEGMENT = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def validate_repo_id(repo_id: str) -> str:
    """Return a repo id of the form name or namespace/name."""

    if not isinstance(repo_id, str):
        raise UsageError("repo id must be a name or namespace/name.")
    parts = repo_id.split("/")
    if len(parts) not in {1, 2} or any(_SEGMENT.fullmatch(part) is None for part in parts):
        raise UsageError("repo id must be a name or namespace/name.")
    return repo_id


def validate_revision(revision: str) -> str:
    """Return a branch, tag, or commit that is safe to put in a Hub URL."""

    if not isinstance(revision, str) or not revision or len(revision) > 256:
        raise UsageError("revision is empty or too long.")
    if revision.strip() != revision:
        raise UsageError("revision must not have leading or trailing whitespace.")
    parts = revision.split("/")
    if any(part in {"", ".", ".."} or _REVISION_SEGMENT.fullmatch(part) is None for part in parts):
        raise UsageError("revision contains characters hf-verify will not send.")
    return revision


def clean_repo_path(path: object) -> str:
    """Return a relative Hub path, or raise ValueError."""

    if not isinstance(path, str) or not path:
        raise ValueError("path is empty")
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise ValueError("path is absolute or contains a backslash")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("path contains an empty or parent segment")
    return path


def clean_sha256(value: object) -> str | None:
    """Return a lowercase sha256 hex digest, None, or raise ValueError."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("sha256 is not a string")
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    if _SHA256.fullmatch(text) is None:
        raise ValueError("sha256 is not 64 hex characters")
    return text


def clean_commit(value: object) -> str | None:
    """Return a 40-character commit hash, or None when the Hub did not send one."""

    if value is None:
        return None
    if not isinstance(value, str):
        return None
    text = value.strip().strip('"').lower()
    if _COMMIT.fullmatch(text) is None:
        return None
    return text


def parse_size(value: object) -> int:
    """Return a non-negative byte size, or raise ValueError."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("size is not a non-negative integer")
    return value

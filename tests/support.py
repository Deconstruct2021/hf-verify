"""Shared builders for offline tests."""

import hashlib
import json
from pathlib import Path

from hf_verify.records import Listing, RemoteFile


COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_files(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        path = root.joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def listing_for(files: dict[str, bytes], *, hashed: set[str] | None = None, repo: str = "example/model-name", revision: str = "main", commit: str | None = COMMIT) -> Listing:
    hashed = set() if hashed is None else hashed
    items = [
        RemoteFile(path=rel, size=len(data), sha256=digest(data) if rel in hashed else None)
        for rel, data in sorted(files.items())
    ]
    return Listing(repo_id=repo, revision=revision, commit=commit, files=tuple(items))


def tree_page(entries: list[dict[str, object]], *, commit: str | None = COMMIT, link: str | None = None, status: int = 200) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    if commit is not None:
        headers["X-Repo-Commit"] = commit
    if link is not None:
        headers["Link"] = link
    return status, headers, json.dumps(entries).encode("utf-8")

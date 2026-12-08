"""Find a repo id and revision from a huggingface_hub cache folder.

The cache layout, documented by huggingface_hub, looks like this:

    models--namespace--name/
      refs/main                 text file containing a commit hash
      snapshots/<commit>/       the files (often symlinks to blobs/)
      blobs/                    file contents, named by hash

A folder named models--namespace--name encodes namespace/name by replacing
"/" with "--". A repository name that itself contains "--" cannot be recovered
unambiguously; pass --repo in that case.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from hf_verify.errors import UsageError
from hf_verify.paths import validate_repo_id, validate_revision

_COMMIT = re.compile(r"^[0-9a-fA-F]{40}$")
_METADATA_DIRS = {"blobs", "refs", "trees", ".no_exist"}


@dataclass(frozen=True)
class LocalLayout:
    """Which directory to read, and what the cache path said about it."""

    scan_root: Path
    repo_id: str | None
    snapshot_revision: str | None
    path_prefix: str


def repo_id_from_cache_dirname(name: str) -> str | None:
    """Return a repo id for a models--* cache directory, or None."""

    prefix = "models--"
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix) :]
    if not rest:
        return None
    repo_id = rest.replace("--", "/")
    try:
        return validate_repo_id(repo_id)
    except UsageError:
        return None


def resolve_layout(
    folder: Path,
    *,
    revision: str | None = None,
    commit: str | None = None,
) -> LocalLayout:
    """Resolve the directory to scan and any repo id or revision encoded in the path."""

    if revision is not None:
        revision = validate_revision(revision)
    if commit is not None:
        commit = validate_revision(commit)
    if not folder.exists():
        raise UsageError("folder does not exist.")
    if not folder.is_dir():
        raise UsageError("folder is not a directory.")
    resolved = folder.resolve()
    found = _find_model_cache(resolved)
    if found is None:
        return LocalLayout(resolved, None, None, "")
    root, repo_id, rest = found
    if not rest:
        if _looks_like_cache_root(root):
            snapshot, snapshot_revision = _select_snapshot(root, revision, commit)
            return LocalLayout(snapshot, repo_id, snapshot_revision, "")
        return LocalLayout(root, repo_id, None, "")
    if rest[0] == "snapshots" and len(rest) >= 2:
        snapshot_revision = rest[1]
        prefix = "/".join(rest[2:])
        return LocalLayout(resolved, repo_id, snapshot_revision, prefix)
    if rest[0] in _METADATA_DIRS:
        raise UsageError(
            "this path is Hugging Face cache metadata, not a snapshot; check snapshots/<commit>."
        )
    return LocalLayout(resolved, repo_id, None, "")


def _find_model_cache(folder: Path) -> tuple[Path, str, tuple[str, ...]] | None:
    parts = folder.parts
    for index, part in enumerate(parts):
        repo_id = repo_id_from_cache_dirname(part)
        if repo_id is None:
            continue
        root = Path(*parts[: index + 1])
        rest = parts[index + 1 :]
        return root, repo_id, rest
    return None


def _looks_like_cache_root(root: Path) -> bool:
    return any((root / name).is_dir() for name in ("snapshots", "refs", "blobs"))


def _select_snapshot(root: Path, revision: str | None, commit: str | None) -> tuple[Path, str]:
    snapshots = root / "snapshots"
    if commit is not None and "/" not in commit:
        candidate = snapshots / commit
        if candidate.is_dir() and _within(snapshots, candidate):
            chosen = candidate.resolve()
            return chosen, chosen.name
    if revision is not None:
        chosen = _resolve_revision(root, revision)
        return chosen, chosen.name
    main_ref = root / "refs" / "main"
    if main_ref.is_file():
        pinned = _read_ref(main_ref)
        candidate = snapshots / pinned
        if candidate.is_dir() and _within(snapshots, candidate):
            chosen = candidate.resolve()
            return chosen, chosen.name
        raise UsageError("refs/main does not point at a local snapshot.")
    if not snapshots.is_dir():
        raise UsageError("this Hugging Face cache folder has no snapshots.")
    found = [child.resolve() for child in snapshots.iterdir() if child.is_dir() and _within(snapshots, child)]
    found.sort(key=lambda path: path.name)
    if len(found) == 1:
        return found[0], found[0].name
    if not found:
        raise UsageError("this Hugging Face cache folder has no snapshots.")
    raise UsageError("this Hugging Face cache folder has more than one snapshot; pass --revision.")


def _resolve_revision(root: Path, revision: str) -> Path:
    snapshots = root / "snapshots"
    if "/" not in revision:
        direct = snapshots / revision
        if direct.is_dir() and _within(snapshots, direct):
            return direct.resolve()
    ref_path = root.joinpath("refs", *revision.split("/"))
    if ref_path.is_file() and _within(root / "refs", ref_path):
        pinned = _read_ref(ref_path)
        candidate = snapshots / pinned
        if candidate.is_dir() and _within(snapshots, candidate):
            return candidate.resolve()
    raise UsageError(f"no local snapshot for revision {revision}.")


def _read_ref(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UsageError(exc.strerror or "could not read the cache ref.") from None
    commit = text.strip()
    if _COMMIT.fullmatch(commit) is None:
        raise UsageError("cache ref does not contain a commit hash.")
    return commit.lower()


def _within(parent: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except (OSError, ValueError):
        return False
    return True

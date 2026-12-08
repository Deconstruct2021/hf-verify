"""Shared records for a Hub file list and a check report."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RemoteFile:
    """One file the Hub (or a manifest) says should be present."""

    path: str
    size: int
    sha256: str | None


@dataclass(frozen=True)
class Listing:
    """Expected files for one repository revision."""

    repo_id: str
    revision: str
    commit: str | None
    files: tuple[RemoteFile, ...]


@dataclass(frozen=True)
class FileResult:
    """One local path compared with the expected file list."""

    path: str
    status: str
    check: str
    expected_size: int | None
    actual_size: int | None
    expected_sha256: str | None
    actual_sha256: str | None
    note: str | None = None


@dataclass(frozen=True)
class Report:
    """Full result of one check."""

    repo_id: str
    revision: str
    commit: str | None
    source: str
    files: tuple[FileResult, ...]

    @property
    def ok(self) -> bool:
        return all(item.status == "ok" for item in self.files)

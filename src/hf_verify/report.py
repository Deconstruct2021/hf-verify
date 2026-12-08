"""Text, JSON, and Markdown renderings of a check report."""

import json
from collections import Counter
from dataclasses import dataclass
from typing import TextIO

from hf_verify.records import FileResult, Report

_LABELS = {
    "ok": "OK",
    "missing": "MISSING",
    "extra": "EXTRA",
    "size-mismatch": "SIZE",
    "hash-mismatch": "HASH",
    "unreadable": "UNREADABLE",
}


@dataclass(frozen=True)
class Summary:
    ok: int
    size_only: int
    missing: int
    extra: int
    size_mismatch: int
    hash_mismatch: int
    unreadable: int


def summarize(files: tuple[FileResult, ...] | list[FileResult]) -> Summary:
    counts: Counter[str] = Counter(item.status for item in files)
    size_only = sum(1 for item in files if item.status == "ok" and item.check == "size-only")
    return Summary(
        ok=counts["ok"],
        size_only=size_only,
        missing=counts["missing"],
        extra=counts["extra"],
        size_mismatch=counts["size-mismatch"],
        hash_mismatch=counts["hash-mismatch"],
        unreadable=counts["unreadable"],
    )


def format_bytes(size: int) -> str:
    """Plain byte count, with a binary unit when the number is at least 1 KiB."""

    if size < 1024:
        return f"{size} bytes"
    value = float(size)
    unit = "KiB"
    for name in ("KiB", "MiB", "GiB", "TiB", "PiB"):
        value /= 1024
        unit = name
        if value < 1024 or name == "PiB":
            break
    return f"{size} bytes ({value:.2f} {unit})"


def describe(result: FileResult) -> str:
    """One plain sentence fragment for a file row."""

    if result.status == "ok" and result.check == "size-only":
        return f"size-only, {format_bytes(_need(result.actual_size))}"
    if result.status == "ok":
        return f"sha256 matches, {format_bytes(_need(result.actual_size))}"
    if result.status == "missing":
        return f"expected {format_bytes(_need(result.expected_size))}"
    if result.status == "extra":
        return f"{format_bytes(_need(result.actual_size))}, not in the file list"
    if result.status == "size-mismatch":
        text = (
            f"expected {format_bytes(_need(result.expected_size))}, "
            f"found {format_bytes(_need(result.actual_size))}"
        )
        if result.note:
            return f"{text} ({result.note})"
        return text
    if result.status == "hash-mismatch":
        expected = result.expected_sha256 or "(none)"
        actual = result.actual_sha256 or "(none)"
        return f"sha256 mismatch, expected {expected}, found {actual}"
    if result.status == "unreadable":
        return result.note or "could not read the file"
    return result.status


def render(report: Report, mode: str, stream: TextIO) -> None:
    if mode == "json":
        json.dump(to_json(report), stream, indent=2)
        stream.write("\n")
    elif mode == "markdown":
        stream.write(to_markdown(report))
    else:
        stream.write(to_text(report))


def to_json(report: Report) -> dict[str, object]:
    summary = summarize(report.files)
    return {
        "repo_id": report.repo_id,
        "revision": report.revision,
        "commit": report.commit,
        "source": report.source,
        "result": "match" if report.ok else "problems found",
        "summary": {
            "ok": summary.ok,
            "size_only": summary.size_only,
            "missing": summary.missing,
            "extra": summary.extra,
            "size_mismatch": summary.size_mismatch,
            "hash_mismatch": summary.hash_mismatch,
            "unreadable": summary.unreadable,
        },
        "files": [
            {
                "path": item.path,
                "status": item.status,
                "check": item.check,
                "detail": describe(item),
                "expected_size": item.expected_size,
                "actual_size": item.actual_size,
                "expected_sha256": item.expected_sha256,
                "actual_sha256": item.actual_sha256,
                "note": item.note,
            }
            for item in report.files
        ],
    }


def to_text(report: Report) -> str:
    summary = summarize(report.files)
    lines = [
        f"repo: {report.repo_id}",
        f"revision: {report.revision}",
        f"commit: {report.commit or '(not reported)'}",
        f"source: {report.source}",
        "",
    ]
    if report.files:
        width = max(len(item.path) for item in report.files)
        for item in report.files:
            label = _LABELS.get(item.status, item.status.upper())
            lines.append(f"{label:<10} {item.path:<{width}}  {describe(item)}")
        lines.append("")
    lines.extend(
        [
            f"ok: {summary.ok} ({summary.size_only} size-only)",
            f"missing: {summary.missing}",
            f"extra: {summary.extra}",
            f"size mismatch: {summary.size_mismatch}",
            f"hash mismatch: {summary.hash_mismatch}",
            f"unreadable: {summary.unreadable}",
            f"result: {'match' if report.ok else 'problems found'}",
            "",
        ]
    )
    return "\n".join(lines)


def to_markdown(report: Report) -> str:
    summary = summarize(report.files)
    commit = report.commit or "(not reported)"
    result = "match" if report.ok else "problems found"
    lines = [
        "# hf-verify",
        "",
        f"- repo: `{_md_code(report.repo_id)}`",
        f"- revision: `{_md_code(report.revision)}`",
        f"- commit: `{_md_code(commit)}`",
        f"- source: {report.source}",
        f"- result: {result}",
        "",
        "| status | path | detail |",
        "| --- | --- | --- |",
    ]
    if report.files:
        for item in report.files:
            label = _LABELS.get(item.status, item.status)
            lines.append(
                f"| {_md_cell(label)} | `{_md_code(item.path)}` | {_md_cell(describe(item))} |"
            )
    else:
        lines.append("| | | no files |")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| | |",
            "| --- | --- |",
            f"| ok | {summary.ok} ({summary.size_only} size-only) |",
            f"| missing | {summary.missing} |",
            f"| extra | {summary.extra} |",
            f"| size mismatch | {summary.size_mismatch} |",
            f"| hash mismatch | {summary.hash_mismatch} |",
            f"| unreadable | {summary.unreadable} |",
            "",
        ]
    )
    return "\n".join(lines)


def _need(size: int | None) -> int:
    return 0 if size is None else size


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _md_code(text: str) -> str:
    return text.replace("`", "'")

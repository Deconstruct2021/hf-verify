"""Report text, JSON, and Markdown."""

import json

from hf_verify.records import FileResult, Report
from hf_verify.report import describe, format_bytes, render, to_json


def _report() -> Report:
    return Report(
        repo_id="example/model-name",
        revision="main",
        commit="a" * 40,
        source="hub",
        files=(
            FileResult("config.json", "ok", "size-only", 2, 2, None, None, None),
            FileResult("missing.json", "missing", "", 4, None, None, None, None),
            FileResult(
                "model.safetensors",
                "hash-mismatch",
                "sha256",
                7,
                7,
                "ab" * 32,
                "cd" * 32,
                None,
            ),
        ),
    )


def test_size_only_is_plain_in_every_format() -> None:
    item = FileResult("config.json", "ok", "size-only", 2, 2, None, None, None)
    assert describe(item).startswith("size-only")
    payload = to_json(_report())
    assert payload["files"][0]["check"] == "size-only"
    assert "size-only" in payload["files"][0]["detail"]
    text = _render("text")
    markdown = _render("markdown")
    assert "size-only" in text
    assert "size-only" in markdown
    assert "problems found" in text
    parsed = json.loads(_render("json"))
    assert parsed["result"] == "problems found"
    assert parsed["summary"]["size_only"] == 1
    assert parsed["summary"]["hash_mismatch"] == 1
    assert parsed["repo_id"] == "example/model-name"


def test_format_bytes_uses_binary_units() -> None:
    assert format_bytes(0) == "0 bytes"
    assert format_bytes(123) == "123 bytes"
    assert format_bytes(1024) == "1024 bytes (1.00 KiB)"
    assert format_bytes(50 * 1024**3) == "53687091200 bytes (50.00 GiB)"


def test_lfs_pointer_note_is_visible() -> None:
    item = FileResult(
        "model.safetensors",
        "size-mismatch",
        "size",
        999,
        40,
        "ab" * 32,
        None,
        "local file is a Git LFS pointer, not the file contents",
    )
    assert "Git LFS pointer" in describe(item)


def _render(mode: str) -> str:
    import io

    stream = io.StringIO()
    render(_report(), mode, stream)
    return stream.getvalue()

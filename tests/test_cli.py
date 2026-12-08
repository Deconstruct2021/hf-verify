"""CLI exit codes, output, offline mode, and token handling."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hf_verify.cli import main
from hf_verify.errors import HubError
from tests.support import COMMIT, digest, tree_page, write_files

TOKEN = "test-token-value"


def _run(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = main(argv, stdout=stdout, stderr=stderr)
    return code, stdout.getvalue(), stderr.getvalue()


def test_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert "manifest" in help_text
    assert "64" in help_text
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "hf-verify 0.1.0"
    assert main(["check", "--help"]) == 0
    assert "cache snapshot" in capsys.readouterr().out


def test_usage_errors(tmp_path: Path) -> None:
    assert _run([])[0] == 64
    code, _out, err = _run(["check"])
    assert code == 64
    assert "error:" in err
    code, _out, err = _run(["check", str(tmp_path / "missing"), "--repo", "example/model-name"])
    assert code == 64
    assert "does not exist" in err
    folder = tmp_path / "model"
    folder.mkdir()
    code, _out, err = _run(["check", str(folder), "--json", "--markdown", "--repo", "example/model-name"])
    assert code == 64
    code, _out, err = _run(["check", str(folder)])
    assert code == 64
    assert "--repo" in err or "pass --repo" in err
    code, _out, err = _run(
        ["check", str(folder), "--repo", "example/model-name", "--manifest", str(tmp_path / "m.json")]
    )
    assert code == 64
    code, _out, err = _run(["nope"])
    assert code == 64


def test_check_match_and_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    write_files(folder, files)
    seen: dict[str, object] = {}

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        seen["auth"] = headers.get("Authorization")
        return tree_page(
            [
                {"type": "file", "path": "config.json", "size": len(files["config.json"])},
                {
                    "type": "file",
                    "path": "model.safetensors",
                    "size": 130,
                    "lfs": {
                        "oid": digest(files["model.safetensors"]),
                        "size": len(files["model.safetensors"]),
                        "pointerSize": 130,
                    },
                },
            ]
        )

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, out, err = _run(["check", str(folder), "--repo", "example/model-name"])
    assert code == 0
    assert "size-only" in out
    assert "sha256 matches" in out
    assert "result: match" in out
    assert str(folder) not in out
    assert "hashing" in err
    assert "model.safetensors" in err
    assert "/resolve/" not in str(seen["url"])

    write_files(folder, {"notes.txt": b"extra"})
    code, out, _err = _run(["check", str(folder), "--repo", "example/model-name", "--json"])
    assert code == 1
    payload = json.loads(out)
    assert payload["result"] == "problems found"
    assert payload["summary"]["extra"] == 1
    assert payload["summary"]["size_only"] == 1
    assert payload["source"] == "hub"
    by_path = {item["path"]: item for item in payload["files"]}
    assert by_path["config.json"]["check"] == "size-only"
    assert by_path["config.json"]["detail"].startswith("size-only")
    assert str(folder) not in out

    code, out, _err = _run(["check", str(folder), "--repo", "example/model-name", "--markdown"])
    assert code == 1
    assert "| status | path | detail |" in out
    assert "size-only" in out


def test_hub_error_is_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    folder.mkdir()

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        raise HubError("Hugging Face Hub returned 404 Not Found for that repo and revision.")

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, out, err = _run(["check", str(folder), "--repo", "example/model-name"])
    assert code == 1
    assert out == ""
    assert "404" in err


def test_token_is_sent_and_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    write_files(folder, {"config.json": b"{}"})
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    seen: dict[str, str] = {}

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        seen["auth"] = headers.get("Authorization", "")
        return tree_page([{"type": "file", "path": "config.json", "size": 2}])

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    manifest = tmp_path / "manifest.json"
    code, out, err = _run(
        ["manifest", "--repo", "example/model-name", "--revision", "main", "-o", str(manifest)]
    )
    assert code == 0
    assert TOKEN not in out
    assert TOKEN not in err
    text = manifest.read_text(encoding="utf-8")
    assert TOKEN not in text
    assert seen["auth"] == f"Bearer {TOKEN}"
    assert TOKEN not in seen["url"]

    code, out, err = _run(["check", str(folder), "--repo", "example/model-name", "--json"])
    assert code == 0
    assert TOKEN not in out
    assert TOKEN not in err


def test_newline_token_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    monkeypatch.setenv("HF_TOKEN", "bad\ntoken")

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        raise AssertionError("must not send a broken token")

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, _out, err = _run(["check", str(folder), "--repo", "example/model-name"])
    assert code == 64
    assert "bad" not in err
    assert "HF_TOKEN" in err


def test_manifest_check_is_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "model"
    data = b"weights"
    write_files(folder, {"config.json": b"{}", "model.safetensors": data})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "hf-verify-manifest",
                "version": 1,
                "repo_id": "example/model-name",
                "revision": "main",
                "commit": COMMIT,
                "files": [
                    {"path": "config.json", "size": 2, "sha256": None},
                    {"path": "model.safetensors", "size": len(data), "sha256": digest(data)},
                ],
            }
        ),
        encoding="utf-8",
    )

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        raise AssertionError("offline check must not call the Hub")

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, out, err = _run(["check", str(folder), "--manifest", str(manifest)])
    assert code == 0
    assert "source: manifest" in out
    assert "size-only" in out
    assert err == "" or "hashing" in err
    assert TOKEN not in out

    code, _out, err = _run(["check", str(folder), "--manifest", str(manifest), "--revision", "main"])
    assert code == 64


def test_failed_manifest_leaves_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "manifest.json"
    target.write_text("old\n", encoding="utf-8")

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        raise HubError("Hugging Face Hub returned 404 Not Found for that repo and revision.")

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, _out, err = _run(["manifest", "--repo", "example/model-name", "-o", str(target)])
    assert code == 1
    assert "404" in err
    assert target.read_text(encoding="utf-8") == "old\n"


def test_cache_root_autodetect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commit = COMMIT
    repo = tmp_path / "hub" / "models--example--model-name"
    snapshot = repo / "snapshots" / commit
    write_files(snapshot, {"config.json": b"{}"})
    write_files(repo / "blobs", {"deadbeef": b"not-a-repo-file"})
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit + "\n", encoding="utf-8")
    seen: dict[str, str] = {}

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        return tree_page([{"type": "file", "path": "config.json", "size": 2}], commit=commit)

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, out, err = _run(["check", str(repo), "--json"])
    assert code == 0, err
    payload = json.loads(out)
    assert payload["repo_id"] == "example/model-name"
    assert payload["revision"] == commit
    assert [item["path"] for item in payload["files"]] == ["config.json"]
    assert f"/tree/{commit}?" in seen["url"]
    assert "deadbeef" not in out


def test_snapshot_revision_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "models--example--model-name"
    snapshot = repo / "snapshots" / COMMIT
    write_files(snapshot, {"config.json": b"{}"})

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return tree_page([{"type": "file", "path": "config.json", "size": 2}], commit="c" * 40)

    monkeypatch.setattr("hf_verify.hub._http_get", transport)
    code, _out, err = _run(["check", str(snapshot), "--revision", "main"])
    assert code == 0
    assert f"local snapshot is {COMMIT}" in err
    assert "comparing to revision main" in err


def test_module_entrypoint() -> None:
    root = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "hf_verify", "--version"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0
    assert completed.stdout.strip() == "hf-verify 0.1.0"


def test_installed_entrypoint() -> None:
    import importlib.metadata as metadata

    try:
        scripts = metadata.entry_points(group="console_scripts")
    except TypeError:
        scripts = metadata.entry_points().get("console_scripts", [])
    matches = [item for item in scripts if item.name == "hf-verify"]
    if not matches:
        pytest.skip("package is not installed")
    assert matches[0].value == "hf_verify.cli:main"


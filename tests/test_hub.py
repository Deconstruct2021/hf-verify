"""Hub file list parsing. The transport is a fake; no socket is opened."""

import urllib.error
import urllib.request

import pytest

from hf_verify.errors import HubError, UsageError
from hf_verify.hub import _SameHostRedirectHandler, _http_get, fetch_listing, token_from_env
from tests.support import COMMIT, tree_page

TOKEN = "test-token-value"


def test_tree_url_lists_files_and_uses_lfs_metadata() -> None:
    seen: dict[str, object] = {}

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        seen["headers"] = dict(headers)
        seen["timeout"] = timeout
        body = tree_page(
            [
                {"type": "directory", "path": "onnx", "size": 0, "oid": "dir"},
                {"type": "file", "path": "config.json", "size": 5, "oid": "git-blob"},
                {
                    "type": "file",
                    "path": "model.safetensors",
                    "size": 130,
                    "lfs": {"oid": "sha256:" + "ab" * 32, "size": 4096, "pointerSize": 130},
                },
            ]
        )
        return body

    listing = fetch_listing("example/model-name", "main", token=TOKEN, transport=transport, timeout=12)
    url = str(seen["url"])
    assert url.startswith("https://huggingface.co/api/models/example/model-name/tree/main?")
    assert "recursive=true" in url
    assert "limit=1000" in url
    assert "expand=" not in url
    assert "/resolve/" not in url
    assert TOKEN not in url
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["User-Agent"].startswith("hf-verify/")
    assert seen["timeout"] == 12
    assert listing.commit == COMMIT
    by_path = {item.path: item for item in listing.files}
    assert set(by_path) == {"config.json", "model.safetensors"}
    assert by_path["config.json"].sha256 is None
    assert by_path["config.json"].size == 5
    assert by_path["model.safetensors"].size == 4096
    assert by_path["model.safetensors"].sha256 == "ab" * 32


def test_pagination_follows_same_host_link_only() -> None:
    calls: list[str] = []

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        assert headers["Authorization"] == f"Bearer {TOKEN}"
        if len(calls) == 1:
            return tree_page(
                [{"type": "file", "path": "config.json", "size": 1}],
                link='<https://huggingface.co/api/models/example/model-name/tree/main?cursor=next>; rel="next"',
            )
        return tree_page([{"type": "file", "path": "model.safetensors", "size": 2, "lfs": {"oid": "cd" * 32, "size": 2}}])

    listing = fetch_listing("example/model-name", "main", token=TOKEN, transport=transport)
    assert [item.path for item in listing.files] == ["config.json", "model.safetensors"]
    assert len(calls) == 2
    assert TOKEN not in calls[1]


def test_refuses_link_off_the_hub() -> None:
    calls: list[str] = []

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        return tree_page(
            [{"type": "file", "path": "config.json", "size": 1}],
            link='<https://example.com/collect>; rel="next"',
        )

    with pytest.raises(HubError, match="huggingface.co"):
        fetch_listing("example/model-name", "main", token=TOKEN, transport=transport)
    assert len(calls) == 1
    assert TOKEN not in str(calls)


def test_relative_next_link_stays_on_the_hub() -> None:
    calls: list[str] = []

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        if len(calls) == 1:
            return tree_page(
                [{"type": "file", "path": "config.json", "size": 1}],
                link='</api/models/example/model-name/tree/main?cursor=2>; rel="next"',
            )
        return tree_page([{"type": "file", "path": "weights.bin", "size": 2}])

    listing = fetch_listing("example/model-name", "main", token=TOKEN, transport=transport)
    assert [item.path for item in listing.files] == ["config.json", "weights.bin"]
    assert calls[1] == "https://huggingface.co/api/models/example/model-name/tree/main?cursor=2"
    assert TOKEN not in calls[1]


def test_repeated_page_and_repeated_path() -> None:
    def repeat_page(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return tree_page(
            [{"type": "file", "path": "config.json", "size": 1}],
            link=f"<{url}>; rel=\"next\"",
        )

    with pytest.raises(HubError, match="repeated a page"):
        fetch_listing("example/model-name", "main", token=None, transport=repeat_page)

    def repeat_path(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        if "cursor" in url:
            return tree_page([{"type": "file", "path": "config.json", "size": 1}])
        return tree_page(
            [{"type": "file", "path": "config.json", "size": 1}],
            link="<https://huggingface.co/api/models/example/model-name/tree/main?cursor=2>; rel=\"next\"",
        )

    with pytest.raises(HubError, match="repeated a path"):
        fetch_listing("example/model-name", "main", token=None, transport=repeat_path)


def test_bad_json_bad_path_and_missing_size() -> None:
    def bad_json(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return 200, {}, b"not-json"

    with pytest.raises(HubError, match="not valid JSON"):
        fetch_listing("example/model-name", "main", token=None, transport=bad_json)

    def bad_path(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return tree_page([{"type": "file", "path": "../secrets", "size": 1}])

    with pytest.raises(HubError, match="bad path"):
        fetch_listing("example/model-name", "main", token=None, transport=bad_path)

    def missing_size(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return tree_page([{"type": "file", "path": "config.json"}])

    with pytest.raises(HubError, match="missing a size"):
        fetch_listing("example/model-name", "main", token=None, transport=missing_size)


def test_unusable_lfs_oid_is_size_only() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return tree_page(
            [{"type": "file", "path": "model.safetensors", "size": 4, "lfs": {"oid": "not-a-hash", "size": 8}}]
        )

    listing = fetch_listing("example/model-name", "main", token=None, transport=transport)
    assert listing.files[0].size == 8
    assert listing.files[0].sha256 is None


def test_revision_with_a_slash_is_encoded() -> None:
    seen: dict[str, str] = {}

    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        return 200, {}, b"[]"

    fetch_listing("example/model-name", "refs/pr/1", token=None, transport=transport)
    assert "/tree/refs%2Fpr%2F1?" in seen["url"]


def test_repo_and_revision_validation() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        raise AssertionError("should not request")

    for repo in ("../example", "example/../name", "https://evil.example/model", "example/name/extra", ""):
        with pytest.raises(UsageError):
            fetch_listing(repo, "main", token=None, transport=transport)
    with pytest.raises(UsageError):
        fetch_listing("example/model-name", "main branch", token=None, transport=transport)
    with pytest.raises(UsageError):
        fetch_listing("example/model-name", "..", token=None, transport=transport)


def test_non_200_from_transport() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return 404, {}, b""

    with pytest.raises(HubError, match="404"):
        fetch_listing("example/model-name", "main", token=None, transport=transport)


def test_commit_header_must_be_40_hex() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        return 200, {"x-repo-commit": "not-a-commit"}, b"[]"

    listing = fetch_listing("example/model-name", "main", token=None, transport=transport)
    assert listing.commit is None


def test_token_from_env_strips_and_rejects_newlines() -> None:
    assert token_from_env({}) is None
    assert token_from_env({"HF_TOKEN": "   "}) is None
    assert token_from_env({"HF_TOKEN": f"  {TOKEN}  "}) == TOKEN
    with pytest.raises(UsageError):
        token_from_env({"HF_TOKEN": "bad\ntoken"})


def test_http_get_refuses_before_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("should not open a connection")

    monkeypatch.setattr(urllib.request, "build_opener", boom)
    for url in (
        "http://huggingface.co/api/models/example/model-name/tree/main",
        "https://example.com/api/models/example/model-name/tree/main",
        "https://user:secret" + "@huggingface.co/api/models/example/model-name/tree/main",
        "file:///tmp/config.json",
    ):
        with pytest.raises(HubError):
            _http_get(url, {"Authorization": f"Bearer {TOKEN}"}, 1.0)


def test_http_error_does_not_include_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    def open_fail(self: object, request: urllib.request.Request, timeout: float | None = None) -> None:
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {"X-Error-Code": "GatedRepo"}, None)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", open_fail)
    with pytest.raises(HubError, match="401") as caught:
        _http_get(
            "https://huggingface.co/api/models/example/model-name/tree/main",
            {"Authorization": f"Bearer {TOKEN}"},
            1.0,
        )
    assert TOKEN not in str(caught.value)
    assert "GatedRepo" in str(caught.value)


def test_redirect_handler_stays_on_the_hub() -> None:
    handler = _SameHostRedirectHandler()
    request = urllib.request.Request(
        "https://huggingface.co/api/models/example/model-name/tree/main",
        headers={"Authorization": f"Bearer {TOKEN}"},
        method="GET",
    )
    with pytest.raises(HubError, match="redirect") as caught:
        handler.redirect_request(request, None, 302, "Found", {}, "https://example.com/steal")
    assert TOKEN not in str(caught.value)
    allowed = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://huggingface.co/api/models/example/model-name/tree/main?cursor=1",
    )
    assert allowed is not None
    assert allowed.get_header("Authorization") == f"Bearer {TOKEN}"


def test_oversized_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import hf_verify.hub as hub

    class Headers(dict):
        pass

    class Response:
        status = 200
        headers = Headers()

        def read(self, n: int) -> bytes:
            return b"x" * n

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    def open_ok(self: object, request: object, timeout: float | None = None) -> Response:
        return Response()

    monkeypatch.setattr(hub, "_MAX_BODY", 8)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", open_ok)
    with pytest.raises(HubError, match="larger"):
        _http_get("https://huggingface.co/api/models/example/model-name/tree/main", {}, 1.0)


def test_unreachable_hub_has_a_fixed_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def open_fail(self: object, request: object, timeout: float | None = None) -> None:
        raise urllib.error.URLError("timed out talking to something")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", open_fail)
    with pytest.raises(HubError, match="Could not reach the Hugging Face Hub") as caught:
        _http_get("https://huggingface.co/api/models/example/model-name/tree/main", {}, 1.0)
    assert "timed out talking" not in str(caught.value)

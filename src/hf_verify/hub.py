"""Fetch a repository file list from the public Hugging Face Hub.

The only request this module makes is GET of the Hub tree API. It does not
request file contents, and it does not send HF_TOKEN anywhere except the
Authorization header of a https://huggingface.co request.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from hf_verify import __version__
from hf_verify.errors import HubError, UsageError
from hf_verify.paths import clean_commit, clean_repo_path, clean_sha256, parse_size, validate_repo_id, validate_revision
from hf_verify.records import Listing, RemoteFile

HUB_HOST = "huggingface.co"
DEFAULT_TIMEOUT = 60.0
_MAX_BODY = 20 * 1024 * 1024
_MAX_PAGES = 10_000
_MAX_FILES = 200_000
_LINK_NEXT = re.compile(r"<([^>]+)>\s*;\s*rel=\"?([^\";]+)\"?", re.IGNORECASE)
_ERROR_CODE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# (url, headers, timeout) -> (status, headers, body)
Transport = Callable[[str, Mapping[str, str], float], tuple[int, Mapping[str, str], bytes]]


def token_from_env(environ: Mapping[str, str]) -> str | None:
    """Read HF_TOKEN. Empty means unset. Newlines are rejected so they cannot break the header."""

    raw = environ.get("HF_TOKEN")
    if raw is None:
        return None
    token = raw.strip()
    if not token:
        return None
    if any(char in token for char in "\r\n\x00"):
        raise UsageError("HF_TOKEN contains a newline or a null byte; refusing to send it.")
    return token


def fetch_listing(
    repo_id: str,
    revision: str,
    *,
    token: str | None,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Transport | None = None,
) -> Listing:
    """Download the file list for one model repo revision."""

    repo_id = validate_repo_id(repo_id)
    revision = validate_revision(revision)
    get = transport or _http_get
    url: str | None = _tree_url(repo_id, revision)
    headers = _request_headers(token)
    files: list[RemoteFile] = []
    seen_paths: set[str] = set()
    seen_urls: set[str] = set()
    commit: str | None = None
    pages = 0
    while url is not None:
        current = url
        _assert_hub_url(url)
        if url in seen_urls:
            raise HubError("Hub pagination repeated a page.")
        seen_urls.add(url)
        pages += 1
        if pages > _MAX_PAGES:
            raise HubError("Hub file list was longer than hf-verify will follow.")
        status, response_headers, body = get(url, headers, timeout)
        response_headers = {key.lower(): value for key, value in response_headers.items()}
        if status != 200:
            raise HubError(f"Hugging Face Hub returned HTTP {status}.")
        if commit is None:
            commit = clean_commit(response_headers.get("x-repo-commit"))
        for item in _parse_page(body):
            if item.path in seen_paths:
                raise HubError("Hub file list repeated a path.")
            seen_paths.add(item.path)
            files.append(item)
            if len(files) > _MAX_FILES:
                raise HubError("Hub file list was longer than hf-verify will hold.")
        nxt = _next_link(response_headers.get("link"))
        # A relative Link still has to be resolved against the Hub URL we just called.
        url = None if nxt is None else urllib.parse.urljoin(current, nxt)
    files.sort(key=lambda item: item.path)
    return Listing(repo_id=repo_id, revision=revision, commit=commit, files=tuple(files))


def _tree_url(repo_id: str, revision: str) -> str:
    repo_path = "/".join(urllib.parse.quote(part, safe="") for part in repo_id.split("/"))
    quoted_revision = urllib.parse.quote(revision, safe="")
    query = urllib.parse.urlencode({"recursive": "true", "limit": "1000"})
    return f"https://{HUB_HOST}/api/models/{repo_path}/tree/{quoted_revision}?{query}"


def _request_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": f"hf-verify/{__version__}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _assert_hub_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != HUB_HOST:
        raise HubError("Refusing a request that is not https://huggingface.co.")
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        raise HubError("Refusing a Hub URL that contains credentials or a non-default port.")


class _SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only when they stay on https://huggingface.co."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        try:
            _assert_hub_url(newurl)
        except HubError:
            raise HubError("Refusing to follow a redirect off https://huggingface.co.") from None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get(url: str, headers: Mapping[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
    _assert_hub_url(url)
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    opener = urllib.request.build_opener(_SameHostRedirectHandler)
    try:
        with opener.open(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            raw_headers = {key.lower(): value for key, value in response.headers.items()}
            body = response.read(_MAX_BODY + 1)
    except HubError:
        raise
    except urllib.error.HTTPError as exc:
        raise _http_status_error(exc) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise HubError("Could not reach the Hugging Face Hub.") from None
    if len(body) > _MAX_BODY:
        raise HubError("Hub response was larger than hf-verify will read.")
    return status, raw_headers, body


def _http_status_error(exc: urllib.error.HTTPError) -> HubError:
    code = exc.code
    suffix = ""
    if exc.headers is not None:
        raw = exc.headers.get("X-Error-Code") or ""
        if isinstance(raw, str) and _ERROR_CODE.fullmatch(raw):
            suffix = f" ({raw})"
    if code == 401:
        text = (
            "Hugging Face Hub returned 401 Unauthorized. "
            "If the repository is gated, set HF_TOKEN and try again."
        )
    elif code == 403:
        text = "Hugging Face Hub returned 403 Forbidden."
    elif code == 404:
        text = "Hugging Face Hub returned 404 Not Found for that repo and revision."
    elif code == 429:
        text = "Hugging Face Hub returned 429 Too Many Requests."
    else:
        text = f"Hugging Face Hub returned HTTP {code}."
    return HubError(text + suffix)


def _next_link(header: str | None) -> str | None:
    if not header:
        return None
    for match in _LINK_NEXT.finditer(header):
        if match.group(2).strip().lower() == "next":
            return match.group(1).strip()
    return None


def _parse_page(body: bytes) -> list[RemoteFile]:
    if body.startswith(b"\xef\xbb\xbf"):
        body = body[3:]
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HubError("Hub file list was not valid JSON.") from None
    if not isinstance(data, list):
        raise HubError("Hub file list was not a JSON list.")
    files: list[RemoteFile] = []
    for entry in data:
        parsed = _parse_entry(entry)
        if parsed is not None:
            files.append(parsed)
    return files


def _parse_entry(entry: object) -> RemoteFile | None:
    if not isinstance(entry, dict):
        raise HubError("Hub file list has an entry that is not an object.")
    if entry.get("type") != "file":
        return None
    try:
        path = clean_repo_path(entry.get("path"))
    except ValueError:
        raise HubError("Hub file list has a bad path.") from None
    lfs = entry.get("lfs")
    sha256: str | None = None
    if isinstance(lfs, dict):
        # The entry's own size is the git-lfs pointer. The file a downloader
        # writes is lfs.size bytes, and lfs.oid is the sha256 of those bytes.
        try:
            size = parse_size(lfs.get("size"))
        except ValueError:
            raise HubError("Hub file list is missing an LFS size.") from None
        raw_hash = lfs.get("oid", lfs.get("sha256"))
        if raw_hash is not None:
            try:
                sha256 = clean_sha256(raw_hash)
            except ValueError:
                sha256 = None
    else:
        try:
            size = parse_size(entry.get("size"))
        except ValueError:
            raise HubError("Hub file list is missing a size.") from None
    return RemoteFile(path=path, size=size, sha256=sha256)

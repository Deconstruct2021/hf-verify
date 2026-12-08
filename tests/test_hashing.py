"""Streaming sha256."""

import hashlib
import io
from pathlib import Path

from hf_verify.hashing import DEFAULT_CHUNK_SIZE, sha256_file, sha256_fileobj


def test_chunk_size_is_a_few_megabytes() -> None:
    assert DEFAULT_CHUNK_SIZE == 8 * 1024 * 1024


def test_file_digest_matches_hashlib(tmp_path: Path) -> None:
    data = b"abc" * 50
    path = tmp_path / "model.safetensors"
    path.write_bytes(data)
    digest, nbytes = sha256_file(path, chunk_size=7)
    assert nbytes == len(data)
    assert digest == hashlib.sha256(data).hexdigest()


def test_reads_in_chunks_and_reports_progress() -> None:
    data = b"0123456789abcdef"
    handle = io.BytesIO(data)
    seen: list[tuple[int, int]] = []
    sizes: list[int] = []
    real_read = handle.read

    def spy(n: int) -> bytes:
        sizes.append(n)
        return real_read(n)

    handle.read = spy  # type: ignore[method-assign]
    digest, nbytes = sha256_fileobj(handle, len(data), 4, lambda done, total: seen.append((done, total)))
    assert digest == hashlib.sha256(data).hexdigest()
    assert nbytes == len(data)
    # Four data reads, then one more that returns EOF.
    assert sizes == [4, 4, 4, 4, 4]
    assert seen[-1] == (len(data), len(data))


def test_empty_file_has_the_empty_digest(tmp_path: Path) -> None:
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    seen: list[tuple[int, int]] = []
    digest, nbytes = sha256_file(path, on_progress=lambda done, total: seen.append((done, total)))
    assert nbytes == 0
    assert digest == hashlib.sha256(b"").hexdigest()
    assert seen == [(0, 0)]

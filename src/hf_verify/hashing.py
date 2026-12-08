"""Streaming sha256 for large model files.

Files are read in fixed-size chunks and never held whole in memory, so a
multi-gigabyte weight file can be hashed on a small machine.
"""

import hashlib
from pathlib import Path
from typing import BinaryIO, Callable

# 8 MiB keeps the read loop cheap without loading a 50 GB file into memory.
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024

ProgressFn = Callable[[int, int], None]


def sha256_fileobj(
    fileobj: BinaryIO,
    total: int,
    chunk_size: int,
    on_progress: ProgressFn | None = None,
) -> tuple[str, int]:
    """Hash bytes from fileobj. Returns (hex digest, number of bytes read)."""

    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    hasher = hashlib.sha256()
    done = 0
    while True:
        block = fileobj.read(chunk_size)
        if not block:
            break
        hasher.update(block)
        done += len(block)
        if on_progress is not None:
            on_progress(done, total)
    if done == 0 and on_progress is not None:
        on_progress(0, total)
    return hasher.hexdigest(), done


def sha256_file(
    path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    on_progress: ProgressFn | None = None,
) -> tuple[str, int]:
    """Hash a file in chunks. Returns (hex digest, number of bytes read)."""

    total = path.stat().st_size
    with path.open("rb") as handle:
        return sha256_fileobj(handle, total, chunk_size, on_progress)

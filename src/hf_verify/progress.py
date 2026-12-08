"""Progress lines for hashing. Written to stderr so stdout stays machine-readable."""

import sys
from typing import TextIO


class Progress:
    """Show hashing progress.

    On a terminal, one line is updated in place. Otherwise a new line is
    written each time another tenth of the file has been read, which stays
    readable in a log.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._count = 0
        self._index = 0
        self._path: str | None = None
        self._bucket = -1
        self._dirty = False
        self._tty = self._stream.isatty()

    def plan(self, count: int) -> None:
        self._count = count

    def update(self, path: str, done: int, total: int) -> None:
        if path != self._path:
            self._finish_line()
            self._path = path
            self._index += 1
            self._bucket = -1
        percent = 100 if total <= 0 else min(100, (done * 100) // total)
        label = f"[{self._index}/{self._count}] " if self._count else ""
        message = f"hashing {label}{path}  {percent}%  {done}/{total} bytes"
        if self._tty:
            self._stream.write("\r" + message)
            self._stream.flush()
            self._dirty = True
            if total <= 0 or done >= total:
                self._finish_line()
            return
        bucket = percent // 10
        if bucket != self._bucket:
            self._bucket = bucket
            print(message, file=self._stream)

    def close(self) -> None:
        self._finish_line()

    def _finish_line(self) -> None:
        if not self._dirty:
            return
        self._stream.write("\n")
        self._stream.flush()
        self._dirty = False

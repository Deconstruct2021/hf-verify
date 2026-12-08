"""Progress lines stay on stderr and do not require a terminal."""

import io

from hf_verify.progress import Progress


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_non_tty_prints_percent_steps() -> None:
    stream = io.StringIO()
    progress = Progress(stream)
    progress.plan(1)
    progress.update("model.safetensors", 0, 100)
    progress.update("model.safetensors", 50, 100)
    progress.update("model.safetensors", 100, 100)
    progress.close()
    text = stream.getvalue()
    assert "hashing [1/1] model.safetensors  0%" in text
    assert "50%" in text
    assert "100%" in text
    assert "\r" not in text


def test_tty_rewrites_one_line() -> None:
    stream = _TTY()
    progress = Progress(stream)
    progress.plan(2)
    progress.update("a.bin", 1, 2)
    progress.update("a.bin", 2, 2)
    progress.close()
    text = stream.getvalue()
    assert "\r" in text
    assert text.endswith("\n")
    assert "hashing [1/2] a.bin" in text

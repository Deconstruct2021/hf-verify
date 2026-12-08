"""Keep the suite offline.

Every test blocks socket connections. Hub responses are fakes passed in by the
test, so CI must not call huggingface.co or any other host.
"""

import socket

import pytest


def _blocked(*args: object, **kwargs: object) -> None:
    raise AssertionError("hf-verify tests must not use the network")


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


@pytest.fixture(autouse=True)
def _clear_hf_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)

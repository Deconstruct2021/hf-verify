# Contributing

Thanks for looking at hf-verify. The project is a small command-line checker. Keep it that way.

## Setup

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
pytest
```

The `[dev]` extra installs pytest. The installed tool still has no runtime dependencies. HTTP uses `urllib` from the standard library. Please do not add `requests`, `httpx`, or `huggingface_hub` to the runtime.

## Tests

Tests must not call the network. `tests/conftest.py` blocks socket connections, and Hub responses are fakes. If a test needs a file list, pass a fake transport or a manifest. Do not skip the block to hit the real Hub.

GitHub Actions runs the same suite on Ubuntu, Windows, and macOS, on Python 3.10 and 3.12. The workflow has `permissions: contents: read`.

## What belongs in the repository

- The author name to use is Deconstruct.
- Do not commit access tokens, emails, personal paths, machine names, or private model lists.
- Example repos in docs and tests stay generic, such as `example/model-name`.
- A manifest written by the tool must not contain `HF_TOKEN`. Tests cover that. Keep it true if you change the writer.

## Changes

Prefer a small change with a test that fails before the change and passes after it. Exit codes stay `0` for a match, `1` for problems, and `64` for usage errors.

The license is MIT. The copyright line is `Copyright (c) 2026 Deconstruct`.

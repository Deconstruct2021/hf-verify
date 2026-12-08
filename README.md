# hf-verify

`hf-verify` checks that a local folder of Hugging Face model files is complete and matches the file list the Hub publishes. It reports missing files, extra files, size mismatches, and sha256 mismatches.

It does not download model files. It does not load them, import them, or execute them. The only network request it makes is a read of the public Hub tree API (paths, sizes, and LFS sha256), and it skips the network entirely when you pass a manifest.

Where the Hub publishes a sha256, a match proves the local file is those exact bytes. Where it does not, the check is size only, and the report says so. A match is integrity against the Hub, not a judgment that the files are safe to load or run. hf-verify pairs with the scanner [model-airlock](https://github.com/Deconstruct2021/model-airlock).

## Install

Python 3.10 or newer. The runtime uses the standard library only.

```bash
pip install .
hf-verify --help
```

## Check a folder

```bash
hf-verify check ./model --repo example/model-name
hf-verify check ./model --repo example/model-name --revision main
hf-verify check ./model --repo example/model-name --json
hf-verify check ./model --repo example/model-name --markdown
```

`--json` and `--markdown` are mutually exclusive. The default is plain text. Progress lines go to stderr. The report goes to stdout.

```text
repo: example/model-name
revision: main
commit: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
source: hub

OK         config.json        size-only, 12 bytes
OK         model.safetensors  sha256 matches, 4 bytes

ok: 2 (1 size-only)
missing: 0
extra: 0
size mismatch: 0
hash mismatch: 0
unreadable: 0
result: match
```

`size-only` means the Hub did not publish a sha256 for that file. Small files stored in git are like that: the tree lists a size and a git object id, not a sha256 of the raw bytes. hf-verify checks the size and says so. It does not pretend that was a hash check.

LFS files are different. The tree entry's own size is the git-lfs pointer, which is about a hundred bytes. The file a finished download contains is `lfs.size` bytes, and `lfs.oid` is the sha256 of those bytes. hf-verify compares against that size and hash. A leftover pointer file is a size mismatch, and the report says it is a Git LFS pointer rather than the file contents.

Files are hashed in 8 MiB chunks, so a 50 GB weight does not have to fit in memory. Hashing starts only when the size already matches. Extra files are listed and not hashed.

## Cache folders

huggingface_hub stores a repo in a folder named `models--namespace--name`, with `refs/`, `snapshots/<commit>/`, and `blobs/`. The usual root is `~/.cache/huggingface/hub`.

```bash
hf-verify check ~/.cache/huggingface/hub/models--example--model-name
hf-verify check ~/.cache/huggingface/hub/models--example--model-name/snapshots/<commit>
```

From that layout, hf-verify fills in the repo id and the revision when you do not pass them. At the cache root it uses `refs/main` when that file exists, otherwise the only snapshot. If several snapshots exist and there is no ref to follow, pass `--revision`.

Snapshot entries are often symlinks into `blobs/`. The check follows file symlinks and hashes the bytes they point at. It does not follow directory symlinks.

A repository name that itself contains `--` cannot be recovered from the folder name, because the cache encodes `/` as `--`. Pass `--repo` in that case.

`.cache/huggingface` download metadata is ignored. Other local files the Hub does not list, including OS junk and a `.git` directory, are reported as extra.

## Offline manifest

```bash
hf-verify manifest --repo example/model-name --revision main -o manifest.json
hf-verify check ./model --manifest manifest.json
```

The manifest is the expected list: repo, revision, commit when the Hub sent one, and each path with its size and sha256 (or `null` when the Hub published no sha256). The check then makes no network calls. Do not combine `--manifest` with `--repo` or `--revision`.

The manifest is not a token and does not contain one.

## HF_TOKEN

Public repos need no token. For a gated repo, set `HF_TOKEN` in the environment. hf-verify sends it only as an `Authorization: Bearer` header on `https://huggingface.co`. It is not written into the manifest, not printed, and not placed in the URL. An empty value is treated as unset. A token that contains a newline is refused and is not sent.

Redirects that leave `https://huggingface.co` are refused, so the token is not forwarded to another host.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Every listed file matches. Size-only files count as matches. An empty list matches an empty folder. |
| 1 | A problem was found (missing, extra, size mismatch, hash mismatch, unreadable file), or the Hub file list could not be fetched. |
| 64 | The command could not be run: bad arguments, missing folder, or a manifest that cannot be read. |

## Limits

- Model repositories on `https://huggingface.co` only. Dataset and space repos are not queried.
- The tool does not phone home. With `--manifest`, it does not use the network at all.
- A sha256 match is only as good as the hash the Hub published. Files with no published sha256 are size-only, and the report says that plainly.
- This is not a safety check. Use [model-airlock](https://github.com/Deconstruct2021/model-airlock) if you need a scanner. hf-verify only answers whether the local files match the Hub's list.

## Development

```bash
pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Tests mock the Hub and do not open network connections.

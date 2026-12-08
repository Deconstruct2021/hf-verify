"""Command line for hf-verify."""

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence, TextIO

from hf_verify import __version__
from hf_verify.cache_layout import LocalLayout, resolve_layout
from hf_verify.compare import compare_files
from hf_verify.errors import EXIT_OK, EXIT_PROBLEMS, EXIT_USAGE, CheckError, HubError, UsageError
from hf_verify.hub import fetch_listing, token_from_env
from hf_verify.manifest import dump_manifest, load_manifest
from hf_verify.progress import Progress
from hf_verify.records import Listing, Report
from hf_verify.report import render


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    """Run hf-verify. Returns 0, 1, or 64."""

    if stdout is None:
        _prepare_stdio(sys.stdout)
    if stderr is None:
        _prepare_stdio(sys.stderr)
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        return _run(argv, out, err)
    except UsageError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE
    except (HubError, CheckError) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_PROBLEMS
    except SystemExit as exc:
        code = exc.code
        if code is None or code == 0:
            return EXIT_OK
        if isinstance(code, int):
            return code
        return EXIT_USAGE


def _prepare_stdio(stream: TextIO) -> None:
    """Use UTF-8 when the console encoding would reject a non-ASCII filename."""

    encoding = getattr(stream, "encoding", None)
    if isinstance(encoding, str) and encoding.lower().replace("-", "") == "utf8":
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return


def _run(argv: Sequence[str] | None, stdout: TextIO, stderr: TextIO) -> int:
    parser = _parser(stderr)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "check":
        return _cmd_check(args, stdout, stderr)
    if args.command == "manifest":
        return _cmd_manifest(args, stdout)
    raise UsageError("unknown command.")


def _parser(stderr: TextIO) -> argparse.ArgumentParser:
    _Parser.stderr_stream = stderr
    parser = _Parser(
        prog="hf-verify",
        description=(
            "Check that local Hugging Face model files are complete and match "
            "the file list published by the Hub. Does not download, load, or execute model files."
        ),
        epilog="Exit codes: 0 match, 1 problems found, 64 usage error.",
    )
    parser.add_argument("--version", action="version", version=f"hf-verify {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="compare a local folder to the Hub or to a manifest")
    check.add_argument("folder", type=Path, help="local directory to check")
    check.add_argument("--repo", help="Hub repo id, for example example/model-name")
    check.add_argument(
        "--revision",
        default=None,
        help="branch, tag, or commit. Defaults to the cache snapshot when the folder is a Hub cache, otherwise main",
    )
    check.add_argument(
        "--manifest",
        type=Path,
        help="expected file list from `hf-verify manifest`. No network is used",
    )
    output = check.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print a JSON report")
    output.add_argument("--markdown", action="store_true", help="print a Markdown report")

    manifest = sub.add_parser("manifest", help="save the Hub file list for an offline check")
    manifest.add_argument("--repo", required=True, help="Hub repo id, for example example/model-name")
    manifest.add_argument("--revision", default="main", help="branch, tag, or commit (default: main)")
    manifest.add_argument("-o", "--output", required=True, type=Path, help="where to write the manifest JSON")
    return parser


class _Parser(argparse.ArgumentParser):
    stderr_stream: TextIO = sys.stderr

    def error(self, message: str) -> None:
        self.print_usage(self.stderr_stream)
        raise UsageError(message)


def _cmd_check(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    if args.manifest is not None and args.repo:
        raise UsageError("pass either --repo or --manifest, not both.")
    if args.manifest is not None and args.revision is not None:
        raise UsageError("--revision cannot be combined with --manifest.")

    listing: Listing | None = None
    if args.manifest is not None:
        listing = load_manifest(args.manifest)
        layout = resolve_layout(args.folder, revision=listing.revision, commit=listing.commit)
        _note_manifest(layout, listing, stderr)
        source = "manifest"
        report_listing = listing
    else:
        layout = resolve_layout(args.folder, revision=args.revision)
        repo_id = args.repo or layout.repo_id
        if not repo_id:
            raise UsageError("pass --repo, or point at a huggingface_hub cache snapshot.")
        revision = args.revision or layout.snapshot_revision or "main"
        _note_hub(layout, args.repo, revision, stderr)
        token = token_from_env(os.environ)
        report_listing = fetch_listing(repo_id, revision, token=token)
        source = "hub"

    progress = Progress(stderr)
    files = compare_files(report_listing.files, layout.scan_root, layout.path_prefix, progress)
    report = Report(
        repo_id=report_listing.repo_id,
        revision=report_listing.revision,
        commit=report_listing.commit,
        source=source,
        files=tuple(files),
    )
    mode = "json" if args.json else "markdown" if args.markdown else "text"
    render(report, mode, stdout)
    return EXIT_OK if report.ok else EXIT_PROBLEMS


def _cmd_manifest(args: argparse.Namespace, stdout: TextIO) -> int:
    token = token_from_env(os.environ)
    listing = fetch_listing(args.repo, args.revision, token=token)
    dump_manifest(listing, args.output)
    print(
        f"wrote {args.output.name} ({len(listing.files)} files, {listing.repo_id}, revision {listing.revision})",
        file=stdout,
    )
    return EXIT_OK


def _note_hub(layout: LocalLayout, requested_repo: str | None, revision: str, stderr: TextIO) -> None:
    if requested_repo and layout.repo_id and requested_repo != layout.repo_id:
        print(
            f"note: cache folder looks like {layout.repo_id}; using --repo {requested_repo}",
            file=stderr,
        )
    if layout.snapshot_revision and layout.snapshot_revision != revision:
        print(
            f"note: local snapshot is {layout.snapshot_revision}; comparing to revision {revision}",
            file=stderr,
        )


def _note_manifest(layout: LocalLayout, listing: Listing, stderr: TextIO) -> None:
    if layout.repo_id and layout.repo_id != listing.repo_id:
        print(
            f"note: cache folder looks like {layout.repo_id}; manifest is {listing.repo_id}",
            file=stderr,
        )
    if layout.snapshot_revision and layout.snapshot_revision != listing.revision:
        print(
            f"note: local snapshot is {layout.snapshot_revision}; manifest revision is {listing.revision}",
            file=stderr,
        )

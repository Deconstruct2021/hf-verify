"""Exit codes and errors the CLI reports."""

EXIT_OK = 0
EXIT_PROBLEMS = 1
EXIT_USAGE = 64


class UsageError(Exception):
    """The command line, manifest, or local folder cannot be used."""


class HubError(Exception):
    """The Hub file list could not be fetched or parsed."""


class CheckError(Exception):
    """The local folder could not be listed, so the check would be untrustworthy."""

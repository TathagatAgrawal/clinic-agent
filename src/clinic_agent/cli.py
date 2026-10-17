"""Command-line entry point (``clinic-agent``). Subcommands are added by later phases."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from clinic_agent import __version__

COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {}


def _version(_: argparse.Namespace) -> int:
    """Print the application version.

    Args:
        _: Parsed arguments (unused).

    Returns:
        Process exit code ``0``.
    """
    print(__version__)
    return 0


COMMANDS["version"] = ("Print the application version", _version)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per registered command.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="clinic-agent", description="AI Clinic Scheduler tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, _) in COMMANDS.items():
        subparsers.add_parser(name, help=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    _, handler = COMMANDS[args.command]
    return handler(args)

"""Command-line entry point (``clinic-agent``). Later phases register more subcommands."""

from __future__ import annotations

import argparse
import getpass
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import structlog

from clinic_agent import __version__
from clinic_agent.auth.service import RegistrationError, create_staff_user
from clinic_agent.db.engine import get_session_factory


@dataclass(frozen=True)
class Command:
    """A registered CLI subcommand.

    Attributes:
        name: Subcommand name.
        help: One-line description.
        handler: Function run with the parsed arguments; returns the process exit code.
        configure: Optional function adding arguments to the subparser.
    """

    name: str
    help: str
    handler: Callable[[argparse.Namespace], int]
    configure: Callable[[argparse.ArgumentParser], None] | None = None


def _version(_: argparse.Namespace) -> int:
    """Print the application version.

    Args:
        _: Parsed arguments (unused).

    Returns:
        Process exit code ``0``.
    """
    print(__version__)
    return 0


def _configure_create_user(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``create-user``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument("--role", choices=["staff", "admin"], required=True)
    parser.add_argument("--email", required=True)


def _create_user(args: argparse.Namespace) -> int:
    """Create a staff or admin account, prompting for the password.

    Args:
        args: Parsed arguments with ``role`` and ``email``.

    Returns:
        ``0`` on success, ``1`` if the input is invalid or the account exists.
    """
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        print("Passwords do not match.", file=sys.stderr)
        return 1
    structlog.contextvars.bind_contextvars(request_id="cli")
    with get_session_factory()() as db:
        try:
            user = create_staff_user(db, email=args.email, password=password, role=args.role)
        except RegistrationError as error:
            print(str(error), file=sys.stderr)
            return 1
        db.commit()
    print(f"Created {user.role} account for {user.email}")
    return 0


COMMANDS: list[Command] = [
    Command("version", "Print the application version", _version),
    Command(
        "create-user",
        "Create a staff or admin account",
        _create_user,
        _configure_create_user,
    ),
]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per registered command.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="clinic-agent", description="AI Clinic Scheduler tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        subparser = subparsers.add_parser(command.name, help=command.help)
        if command.configure:
            command.configure(subparser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    handlers = {command.name: command.handler for command in COMMANDS}
    return handlers[args.command](args)

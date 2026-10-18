"""Command-line entry point (``clinic-agent``). Later phases register more subcommands."""

from __future__ import annotations

import argparse
import getpass
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import structlog

from clinic_agent import __version__
from clinic_agent.auth.actor import Actor
from clinic_agent.auth.service import RegistrationError, create_staff_user
from clinic_agent.clock import clinic_tz
from clinic_agent.db.engine import get_session_factory
from clinic_agent.db.models import Doctor
from clinic_agent.scheduling.leave import add_leave
from clinic_agent.seed import DEMO_PASSWORD, seed_all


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


def _seed(_: argparse.Namespace) -> int:
    """Load specialties, doctors, hours and (in dev) demo accounts.

    Args:
        _: Parsed arguments (unused).

    Returns:
        Process exit code ``0``.
    """
    structlog.contextvars.bind_contextvars(request_id="cli")
    with get_session_factory()() as db:
        summary = seed_all(db, compute_embeddings=True)
        db.commit()
    print(
        f"Seeded {summary.appointment_types} appointment types, {summary.specialties} specialties "
        f"and {summary.doctors} doctors."
    )
    if summary.demo_users:
        print(f"Created demo accounts {', '.join(summary.demo_users)} (password: {DEMO_PASSWORD})")
    return 0


def _configure_add_leave(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``add-leave``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument("--doctor", required=True, help="Doctor name (case-insensitive substring)")
    parser.add_argument("--from", dest="from_date", required=True, type=date.fromisoformat)
    parser.add_argument("--to", dest="to_date", required=True, type=date.fromisoformat)
    parser.add_argument("--note", default=None)
    parser.add_argument("--kind", choices=["leave", "blocked"], default="leave")


def _add_leave(args: argparse.Namespace) -> int:
    """Block a doctor's time between two clinic-local dates (inclusive) and list conflicts.

    Args:
        args: Parsed arguments.

    Returns:
        ``0`` on success, ``1`` if the doctor is not found or the name is ambiguous.
    """
    structlog.contextvars.bind_contextvars(request_id="cli")
    tz = clinic_tz()
    start_at = datetime.combine(args.from_date, time.min, tzinfo=tz).astimezone(UTC)
    end_at = datetime.combine(args.to_date + timedelta(days=1), time.min, tzinfo=tz).astimezone(UTC)
    with get_session_factory()() as db:
        matches = [
            doctor
            for doctor in db.query(Doctor).all()
            if args.doctor.lower() in doctor.display_name.lower()
        ]
        if len(matches) != 1:
            print(f"Expected exactly one doctor matching '{args.doctor}', found {len(matches)}.")
            return 1
        conflicts = add_leave(
            db,
            Actor.system(),
            doctor_id=matches[0].id,
            start_at=start_at,
            end_at=end_at,
            kind=args.kind,
            note=args.note,
        )
        db.commit()
    print(f"Blocked {matches[0].display_name} from {args.from_date} to {args.to_date}.")
    for appointment in conflicts:
        local = appointment.start_at.astimezone(tz)
        print(f"  CONFLICT: appointment {appointment.id} at {local:%Y-%m-%d %H:%M} needs handling")
    return 0


def _purge(_: argparse.Namespace) -> int:
    """Close idle intakes, expire stale offers and delete dead sessions.

    Args:
        _: Parsed arguments (unused).

    Returns:
        Process exit code ``0``.
    """
    from clinic_agent.maintenance import purge

    structlog.contextvars.bind_contextvars(request_id="cli")
    with get_session_factory()() as db:
        summary = purge(db)
        db.commit()
    print(
        f"Abandoned {summary.intakes_abandoned} idle intakes, expired {summary.offers_expired} "
        f"offers, deleted {summary.sessions_deleted} sessions."
    )
    return 0


def _configure_eval_routing(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``eval-routing``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument("--rerank", action="store_true", help="Also evaluate the LLM re-rank stage")
    parser.add_argument("--sweep", action="store_true", help="Try a grid of threshold values")
    parser.add_argument("--rpm", type=int, default=None, help="Live LLM calls per minute")
    parser.add_argument("--model", default=None, help="Model override for --rerank")
    parser.add_argument(
        "--router",
        choices=["similarity", "classifier", "both"],
        default="similarity",
        help="Compare the similarity router and the trained classifier on the test split",
    )
    parser.add_argument(
        "--classifier-policy",
        default="routing_policy.v3.yaml",
        help="Routing policy file giving the classifier artifact and p_min (with --router)",
    )
    parser.add_argument(
        "--split",
        choices=["test", "heldout"],
        default="test",
        help="Evaluation split for --router (heldout is meant to be evaluated once)",
    )
    parser.add_argument(
        "--artifact", default=None, help="Classifier artifact override (no extension)"
    )
    parser.add_argument("--p-min", type=float, default=None, help="p_min override for --router")


def _eval_routing(args: argparse.Namespace) -> int:
    """Run the routing evaluation.

    Args:
        args: Parsed arguments.

    Returns:
        The exit code.
    """
    from clinic_agent.config import get_settings
    from clinic_agent.evaluation.runner import run_routing_eval

    if args.router != "similarity":
        from clinic_agent.evaluation.router_eval import run_router_comparison

        return run_router_comparison(args)
    args.rpm = args.rpm or get_settings().llm_rpm_limit
    return run_routing_eval(args)


def _configure_train_router(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``train-router``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument("--out", default=None, help="Artifact path without extension")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the cross-validation folds")
    parser.add_argument(
        "--embedding-model", default=None, help="fastembed model id (default: the configured one)"
    )


def _train_router(args: argparse.Namespace) -> int:
    """Train the specialty router classifier and write its artifact.

    Args:
        args: Parsed arguments (``out``, ``seed``).

    Returns:
        The process exit code.
    """
    from clinic_agent.training.train import run_train_router

    return run_train_router(args)


def _configure_eval_prompts(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``eval-prompts``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument("--prompt", default="enrich")
    parser.add_argument("--versions", required=True, help="Comma-separated versions, e.g. v1,v2")
    parser.add_argument("--model", default=None, help="Model to evaluate (default: LLM_MODEL)")
    parser.add_argument("--rpm", type=int, default=None, help="Live LLM calls per minute")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N cases")


def _eval_prompts(args: argparse.Namespace) -> int:
    """Run the prompt evaluation.

    Args:
        args: Parsed arguments.

    Returns:
        The exit code.
    """
    from clinic_agent.config import get_settings
    from clinic_agent.evaluation.runner import run_prompt_eval

    args.rpm = args.rpm or get_settings().llm_rpm_limit
    return run_prompt_eval(args)


def _configure_prompts_check(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``prompts-check``.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument(
        "--record-new", action="store_true", help="Record hashes for newly added prompt versions"
    )


def _prompts_check(args: argparse.Namespace) -> int:
    """Validate prompt files and their recorded hashes.

    Args:
        args: Parsed arguments.

    Returns:
        ``0`` if everything is consistent, ``1`` otherwise.
    """
    from clinic_agent.config import get_settings
    from clinic_agent.llm.prompts import PromptRegistry, check_prompts

    problems = check_prompts(get_settings().prompts_dir, record_new=args.record_new)
    registry = PromptRegistry()
    for name in registry.active:
        try:
            registry.get(name)
        except ValueError as error:
            problems.append(str(error))
    for problem in problems:
        print(problem)
    print("Prompts OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


COMMANDS: list[Command] = [
    Command("version", "Print the application version", _version),
    Command(
        "create-user",
        "Create a staff or admin account",
        _create_user,
        _configure_create_user,
    ),
    Command(
        "prompts-check",
        "Validate prompt files and released hashes",
        _prompts_check,
        _configure_prompts_check,
    ),
    Command(
        "eval-routing",
        "Evaluate specialty routing on the labeled cases",
        _eval_routing,
        _configure_eval_routing,
    ),
    Command(
        "train-router",
        "Train and calibrate the specialty router classifier",
        _train_router,
        _configure_train_router,
    ),
    Command(
        "eval-prompts",
        "Compare prompt versions on the labeled cases (live LLM)",
        _eval_prompts,
        _configure_eval_prompts,
    ),
    Command("purge", "Close idle intakes, expire offers, delete dead sessions", _purge),
    Command("seed", "Load specialties, doctors and hours from config/", _seed),
    Command(
        "add-leave",
        "Block a doctor's time and list conflicting appointments",
        _add_leave,
        _configure_add_leave,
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

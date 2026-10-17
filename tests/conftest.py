"""Shared fixtures: a migrated test database, per-test truncation and an HTTP test client."""

from __future__ import annotations

import os

# Tests always run against their own database, never against DATABASE_URL, so a stray setting can
# never point them (and their table clean-up) at real data. CI supplies TEST_DATABASE_URL.
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://localhost/clinic_agent_test"
)
os.environ["ENVIRONMENT"] = "test"
os.environ["GEMINI_API_KEY"] = ""

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from clinic_agent.config import REPO_ROOT  # noqa: E402
from clinic_agent.db.engine import get_engine, get_session_factory  # noqa: E402
from clinic_agent.llm import reset_llm_client, set_llm_client  # noqa: E402
from clinic_agent.matching.index import invalidate_index  # noqa: E402
from clinic_agent.web.ratelimit import limiter  # noqa: E402
from tests.helpers import CsrfClient, new_client  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """Apply all Alembic migrations to the test database once per test session."""
    command.upgrade(Config(str(REPO_ROOT / "alembic.ini")), "head")


@pytest.fixture(autouse=True)
def clean_database(migrated_database: None) -> Iterator[None]:
    """Empty every table after each test so tests do not see each other's data.

    Args:
        migrated_database: Ensures migrations ran first.

    Yields:
        Control to the test.
    """
    set_llm_client(None)  # the zero-LLM path is the default in tests
    limiter.reset()
    yield
    reset_llm_client()
    invalidate_index()
    with get_engine().begin() as connection:
        tables = connection.execute(
            text(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
            )
        ).scalars()
        connection.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))


@pytest.fixture
def client() -> Iterator[CsrfClient]:
    """Provide an HTTP client for the application.

    Yields:
        A Starlette test client that keeps cookies between requests.
    """
    with new_client() as test_client:
        yield test_client


@pytest.fixture
def db() -> Iterator[Session]:
    """Provide a database session for arranging and inspecting data.

    Yields:
        A session; tests commit explicitly when they need data visible to the app.
    """
    with get_session_factory()() as session:
        yield session

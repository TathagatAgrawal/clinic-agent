"""SQLAlchemy engine and session factory construction."""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from clinic_agent.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Create the process-wide engine from settings.

    Returns:
        A pooled SQLAlchemy engine for the configured PostgreSQL database.
    """
    return create_engine(get_settings().database_url, pool_pre_ping=True, future=True)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Create the session factory bound to the process-wide engine.

    Returns:
        A ``sessionmaker`` producing sessions with ``expire_on_commit`` disabled.
    """
    return sessionmaker(bind=get_engine(), expire_on_commit=False)

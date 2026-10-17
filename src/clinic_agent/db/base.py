"""Declarative base, naming conventions and column helpers shared by all ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, MetaData, Uuid, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class of all ORM models, with deterministic constraint names."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {datetime: DateTime(timezone=True), uuid.UUID: Uuid(as_uuid=True)}


def uuid_pk() -> Mapped[uuid.UUID]:
    """Create a UUID primary key column generated in Python and, as a fallback, by Postgres.

    Returns:
        A mapped column definition for use as a model's ``id``.
    """
    return mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


def created_at_col() -> Mapped[datetime]:
    """Create a ``created_at`` column defaulting to the database's current time (UTC instant).

    Returns:
        A mapped timestamptz column.
    """
    return mapped_column(server_default=func.now())


def updated_at_col() -> Mapped[datetime]:
    """Create an ``updated_at`` column refreshed by the ORM on every update.

    Returns:
        A mapped timestamptz column.
    """
    return mapped_column(server_default=func.now(), onupdate=func.now())


def in_list(column: str, values: tuple[str, ...]) -> str:
    """Build the SQL text of a ``column IN (...)`` check constraint.

    Args:
        column: Column name.
        values: Allowed literal values.

    Returns:
        SQL expression text suitable for ``CheckConstraint``.
    """
    quoted = ", ".join(f"'{value}'" for value in values)
    return f"{column} IN ({quoted})"

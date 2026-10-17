"""Identity models: user accounts, server-side sessions and patient profiles."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import CheckConstraint, ForeignKey, Index, LargeBinary, Text
from sqlalchemy.dialects.postgresql import CITEXT, INET
from sqlalchemy.orm import Mapped, mapped_column, relationship

from clinic_agent.db.base import Base, created_at_col, in_list, updated_at_col, uuid_pk

ROLES = ("patient", "staff", "admin")


class UserAccount(Base):
    """A login identity with a role; patients additionally have a :class:`Patient` row."""

    __tablename__ = "user_account"
    __table_args__ = (CheckConstraint(in_list("role", ROLES), name="role"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    email: Mapped[str] = mapped_column(CITEXT, unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(default=True, server_default="true")
    failed_login_count: Mapped[int] = mapped_column(default=0, server_default="0")
    locked_until: Mapped[datetime | None]
    last_login_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    patient: Mapped[Patient | None] = relationship(back_populates="user", uselist=False)


class UserSession(Base):
    """A server-side login session; only the SHA-256 of the cookie token is stored."""

    __tablename__ = "session"
    __table_args__ = (
        Index("ix_session_user_id", "user_id"),
        Index("ix_session_expires_at", "expires_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    token_hash: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user_account.id", ondelete="CASCADE"))
    expires_at: Mapped[datetime]
    last_seen_at: Mapped[datetime]
    ip: Mapped[str | None] = mapped_column(INET)
    user_agent: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_col()

    user: Mapped[UserAccount] = relationship()


class Patient(Base):
    """A patient profile linked one-to-one with a user account."""

    __tablename__ = "patient"

    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user_account.id"), unique=True)
    full_name: Mapped[str] = mapped_column(Text)
    date_of_birth: Mapped[date]
    phone: Mapped[str] = mapped_column(Text)
    ai_notice_version: Mapped[str | None] = mapped_column(Text)
    ai_notice_ack_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    user: Mapped[UserAccount] = relationship(back_populates="patient")

"""Server-side sessions: opaque cookie token, SHA-256 stored in the database."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Patient, UserAccount, UserSession

COOKIE_NAME = "clinic_session"
ABSOLUTE_LIFETIME = timedelta(hours=24)
IDLE_TIMEOUT = {
    "patient": timedelta(hours=8),
    "staff": timedelta(minutes=30),
    "admin": timedelta(minutes=30),
}


def _hash_token(token: str) -> bytes:
    """Hash a raw cookie token for storage and lookup.

    Args:
        token: The raw token from the cookie.

    Returns:
        The SHA-256 digest.
    """
    return hashlib.sha256(token.encode()).digest()


def create_session(
    db: Session,
    user: UserAccount,
    *,
    ip: str | None = None,
    user_agent: str | None = None,
    now: datetime | None = None,
) -> str:
    """Create a login session for a user.

    Args:
        db: Database session.
        user: The authenticated user account.
        ip: Client IP address, if known.
        user_agent: Client user agent string, if known.
        now: Override for the current time (tests).

    Returns:
        The raw token to place in the session cookie; only its hash is stored.
    """
    now = now or utcnow()
    token = secrets.token_urlsafe(32)
    db.add(
        UserSession(
            token_hash=_hash_token(token),
            user_id=user.id,
            expires_at=now + ABSOLUTE_LIFETIME,
            last_seen_at=now,
            ip=ip,
            user_agent=(user_agent or "")[:300] or None,
        )
    )
    db.flush()
    return token


def resolve_session(db: Session, token: str | None, *, now: datetime | None = None) -> Actor | None:
    """Resolve a cookie token to an actor, enforcing absolute and idle expiry.

    Expired sessions are deleted. A valid session has its last-seen time refreshed.

    Args:
        db: Database session.
        token: The raw cookie token, if present.
        now: Override for the current time (tests).

    Returns:
        The authenticated :class:`Actor`, or None if the token is missing, unknown, expired or
        belongs to a deactivated account.
    """
    if not token:
        return None
    now = now or utcnow()
    row = db.execute(
        select(UserSession, UserAccount)
        .join(UserAccount, UserAccount.id == UserSession.user_id)
        .where(UserSession.token_hash == _hash_token(token))
    ).first()
    if row is None:
        return None
    user_session, user = row
    idle_limit = IDLE_TIMEOUT.get(user.role, timedelta(minutes=30))
    if (
        not user.is_active
        or user_session.expires_at <= now
        or user_session.last_seen_at + idle_limit <= now
    ):
        db.delete(user_session)
        db.flush()
        return None
    user_session.last_seen_at = now
    patient_id = None
    if user.role == "patient":
        patient_id = db.scalar(select(Patient.id).where(Patient.user_id == user.id))
    return Actor(user_id=user.id, role=user.role, email=user.email, patient_id=patient_id)


def delete_session(db: Session, token: str | None) -> None:
    """Delete the session for a token, if it exists.

    Args:
        db: Database session.
        token: The raw cookie token.
    """
    if token:
        db.execute(delete(UserSession).where(UserSession.token_hash == _hash_token(token)))

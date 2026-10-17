"""Periodic housekeeping: abandon idle intakes, expire stale offers, delete dead sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, update
from sqlalchemy.orm import Session

from clinic_agent.auth.sessions import IDLE_TIMEOUT
from clinic_agent.clock import utcnow
from clinic_agent.db.models import SlotOffer, UserSession
from clinic_agent.intake.service import IntakeService


@dataclass
class PurgeSummary:
    """What a purge run changed.

    Attributes:
        intakes_abandoned: Unfinished intakes with no recent activity that were closed.
        offers_expired: Open offers past their expiry that were marked expired.
        sessions_deleted: Sessions that had expired or been idle beyond any role's limit.
    """

    intakes_abandoned: int
    offers_expired: int
    sessions_deleted: int


def purge(db: Session, now: datetime | None = None) -> PurgeSummary:
    """Run all housekeeping tasks in the caller's transaction.

    Args:
        db: Database session (the caller commits).
        now: Override for the current time (tests).

    Returns:
        Counts of what was changed.
    """
    now = now or utcnow()
    abandoned = IntakeService().abandon_idle(db, now)
    expired = cast(
        CursorResult[Any],
        db.execute(
            update(SlotOffer)
            .where(SlotOffer.status == "open", SlotOffer.expires_at <= now)
            .values(status="expired")
        ),
    ).rowcount
    longest_idle = max(IDLE_TIMEOUT.values())
    deleted = cast(
        CursorResult[Any],
        db.execute(
            delete(UserSession).where(
                (UserSession.expires_at <= now) | (UserSession.last_seen_at <= now - longest_idle)
            )
        ),
    ).rowcount
    return PurgeSummary(abandoned, expired or 0, deleted or 0)


__all__ = ["PurgeSummary", "purge"]

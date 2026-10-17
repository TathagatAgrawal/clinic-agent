"""Tests for the housekeeping command: idle intakes, stale offers and dead sessions."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.sessions import create_session
from clinic_agent.cli import main
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Intake, SlotOffer, UserAccount, UserSession
from clinic_agent.intake.schemas import IntakeForm
from clinic_agent.intake.service import IntakeService
from clinic_agent.maintenance import purge
from tests.helpers import appointment_type, doctor_named, make_patient, seeded


def test_purge_closes_idle_work_and_removes_dead_sessions(
    db: Session, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only genuinely stale records are touched; fresh ones survive, and the CLI reports counts."""
    seeded(db)
    actor = make_patient(db)
    user = db.get(UserAccount, actor.user_id)
    assert user
    now = utcnow()

    stale = IntakeService().submit(
        db, actor, IntakeForm(concern="A dry cough for the last week", notice_ack=True)
    )
    stale.last_activity_at = now - timedelta(hours=30)
    fresh = IntakeService().submit(
        db, actor, IntakeForm(concern="Itchy rash on my arms for days", notice_ack=True)
    )
    db.flush()
    stale_id, fresh_id = stale.id, fresh.id
    # The second submission superseded the first; reopen it to test idle handling directly.
    stale.status = "awaiting_confirm"

    def offer(expires_in: timedelta, status: str = "open") -> SlotOffer:
        """Create an offer for the fresh intake.

        Args:
            expires_in: Time from now until the offer expires (negative for already expired).
            status: The stored status.

        Returns:
            The stored offer.
        """
        stored = SlotOffer(
            intake_id=fresh_id,
            patient_id=actor.patient_id,
            doctor_id=doctor_named(db, "Dr. Anita Rao").id,
            appointment_type_id=appointment_type(db).id,
            start_at=now + timedelta(days=3),
            rank=1,
            reason_text="test",
            expires_at=now + expires_in,
            status=status,
        )
        db.add(stored)
        return stored

    expired, live, used = (
        offer(-timedelta(minutes=5)),
        offer(timedelta(minutes=20)),
        offer(-timedelta(hours=1), "booked"),
    )

    old = create_session(db, user, now=now - timedelta(days=2))  # past its absolute lifetime
    idle = create_session(db, user, now=now - timedelta(hours=12))  # beyond any idle limit
    keep = create_session(db, user, now=now - timedelta(hours=1))
    assert old and idle and keep
    db.commit()

    summary = purge(db, now)
    assert (summary.intakes_abandoned, summary.offers_expired, summary.sessions_deleted) == (
        1,
        1,
        2,
    )
    db.commit()
    db.expire_all()
    assert db.get(Intake, stale_id).status == "abandoned"  # type: ignore[union-attr]
    assert db.get(Intake, fresh_id).status == "awaiting_confirm"  # type: ignore[union-attr]
    assert db.get(SlotOffer, expired.id).status == "expired"  # type: ignore[union-attr]
    assert db.get(SlotOffer, live.id).status == "open"  # type: ignore[union-attr]
    assert db.get(SlotOffer, used.id).status == "booked"  # type: ignore[union-attr]
    assert len(db.scalars(select(UserSession)).all()) == 1
    assert purge(db, now).intakes_abandoned == 0  # running it again changes nothing

    assert main(["purge"]) == 0
    assert "Abandoned" in capsys.readouterr().out

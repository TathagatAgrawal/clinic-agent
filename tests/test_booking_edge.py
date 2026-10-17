"""Edge-case tests for booking: concurrency, atomicity, policy boundaries and auditability."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import (
    ConcurrentModification,
    IdempotencyConflict,
    InvalidTransition,
    PatientOverlap,
    PolicyViolation,
    SlotUnavailable,
)
from clinic_agent.booking.service import BookingService
from clinic_agent.clock import utcnow
from clinic_agent.db.engine import get_session_factory
from clinic_agent.db.models import Appointment, AuditEvent, Doctor, Notification
from clinic_agent.scheduling.slots import SlotService
from tests.helpers import (
    appointment_type,
    direct_visit,
    doctor_named,
    make_patient,
    make_staff,
    seeded,
)


def _slots(db: Session, doctor: Doctor, days_from: int = 3, code: str = "consultation") -> list:
    """List a doctor's bookable slots a few days from now.

    Args:
        db: Database session.
        doctor: The doctor.
        days_from: How many days ahead the window starts.
        code: Appointment type code.

    Returns:
        Slots, earliest first.
    """
    now = utcnow()
    return SlotService().find_slots(
        db,
        [doctor.id],
        appointment_type(db, code),
        now + timedelta(days=days_from),
        now + timedelta(days=days_from + 10),
        now,
    )[doctor.id]


def _book(
    db: Session, actor: Actor, doctor: Doctor, start: datetime, key: str, **kw
) -> Appointment:  # noqa: ANN003
    """Book a consultation for an actor.

    Args:
        db: Database session.
        actor: A patient or staff actor.
        doctor: The doctor.
        start: Slot start.
        key: Idempotency key.
        **kw: Extra arguments for ``BookingService.book``.

    Returns:
        The booked appointment.
    """
    return BookingService().book(
        db,
        actor,
        patient_id=kw.pop("patient_id", actor.patient_id),
        doctor_id=doctor.id,
        appointment_type_id=appointment_type(db, kw.pop("code", "consultation")).id,
        start_at=start,
        idempotency_key=key,
        **kw,
    )


def test_concurrent_requests_cannot_double_book(db: Session) -> None:
    """Eight patients race for one slot: exactly one wins, the rest are told it is taken."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    patients = [make_patient(db, f"p{i}@example.com", f"Patient {i}") for i in range(8)]
    slot = _slots(db, rao)[0]
    barrier = threading.Barrier(len(patients))

    def attempt(actor: Actor) -> str:
        """Try to book the shared slot in a separate transaction.

        Args:
            actor: The patient attempting the booking.

        Returns:
            ``ok`` if booked, ``taken`` if the slot was no longer available.
        """
        with get_session_factory()() as session:
            barrier.wait()
            try:
                _book(session, actor, rao, slot.start_at, f"race-{actor.patient_id}")
                session.commit()
                return "ok"
            except SlotUnavailable:
                session.rollback()
                return "taken"

    with ThreadPoolExecutor(len(patients)) as pool:
        outcomes = list(pool.map(attempt, patients))
    assert sorted(outcomes) == ["ok"] + ["taken"] * 7
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Appointment)) == 1


def test_retried_request_with_the_same_key_creates_one_appointment(db: Session) -> None:
    """Simultaneous duplicate submissions (double clicks) all get the same appointment back."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    actor = make_patient(db)
    slot = _slots(db, rao)[0]
    barrier = threading.Barrier(6)

    def attempt(_: int) -> str:
        """Submit the same booking request.

        Args:
            _: Unused worker index.

        Returns:
            The id of the appointment the request resolved to.
        """
        with get_session_factory()() as session:
            barrier.wait()
            appointment = _book(session, actor, rao, slot.start_at, "double-click")
            session.commit()
            return str(appointment.id)

    with ThreadPoolExecutor(6) as pool:
        ids = list(pool.map(attempt, range(6)))
    assert len(set(ids)) == 1
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Appointment)) == 1
    with pytest.raises(IdempotencyConflict):  # the same key must not be reused for another slot
        _book(db, actor, rao, _slots(db, rao)[5].start_at, "double-click")


def test_a_patient_cannot_be_in_two_places_at_once(db: Session) -> None:
    """Booking two doctors at the same time concurrently yields one visit and one overlap error."""
    seeded(db)
    rao, singh = doctor_named(db, "Dr. Anita Rao"), doctor_named(db, "Dr. Arjun Singh")
    actor = make_patient(db)
    shared = sorted(
        {s.start_at for s in _slots(db, rao)} & {s.start_at for s in _slots(db, singh)}
    )[0]
    barrier = threading.Barrier(2)

    def attempt(doctor: Doctor) -> str:
        """Book the same time with one of the two doctors.

        Args:
            doctor: The doctor to book.

        Returns:
            ``ok`` or ``overlap``.
        """
        with get_session_factory()() as session:
            barrier.wait()
            try:
                _book(session, actor, doctor, shared, f"two-places-{doctor.id}")
                session.commit()
                return "ok"
            except PatientOverlap:
                session.rollback()
                return "overlap"

    with ThreadPoolExecutor(2) as pool:
        outcomes = sorted(pool.map(attempt, [rao, singh]))
    assert outcomes == ["ok", "overlap"]


def test_failed_reschedule_leaves_the_original_untouched(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the new slot cannot be secured, the original stays confirmed and nothing is written."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    mine, other = make_patient(db), make_patient(db, "other@example.com", "Other Person")
    slots = _slots(db, rao)
    original = _book(db, mine, rao, slots[0].start_at, "orig")
    taken = _book(db, other, rao, slots[6].start_at, "taken")
    db.commit()
    audits_before = db.scalar(select(func.count()).select_from(AuditEvent))

    # Even if the availability check wrongly said yes, the exclusion constraint refuses the move.
    monkeypatch.setattr(SlotService, "is_bookable", lambda *args, **kwargs: True)
    with pytest.raises(SlotUnavailable):
        BookingService().reschedule(
            db,
            mine,
            original.id,
            new_doctor_id=rao.id,
            new_start_at=taken.start_at,
            idempotency_key="move",
        )
    db.expire_all()
    assert db.get(Appointment, original.id).status == "confirmed"  # type: ignore[union-attr]
    assert db.scalar(select(func.count()).select_from(Appointment)) == 2
    assert db.scalar(select(func.count()).select_from(AuditEvent)) == audits_before


def test_change_and_cancellation_policy_boundaries(db: Session) -> None:
    """Patients may change visits up to exactly 12 hours before; staff need a reason after."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    patient, staff = make_patient(db), make_staff(db)
    service = BookingService()
    start = _slots(db, rao)[0].start_at
    cutoff = timedelta(hours=12)

    def visit(offset: int) -> Appointment:
        """Create a direct visit a number of 15-minute steps after the first slot.

        Args:
            offset: Number of steps.

        Returns:
            The stored appointment.
        """
        return direct_visit(db, patient, rao, start + timedelta(minutes=15 * offset))

    exact = visit(0)
    assert service.cancel(db, patient, exact.id, now=exact.start_at - cutoff).status == "cancelled"
    late = visit(1)
    with pytest.raises(PolicyViolation) as refused:
        service.cancel(db, patient, late.id, now=late.start_at - cutoff + timedelta(minutes=1))
    assert refused.value.code == "cutoff"

    # Staff must give a reason inside the window, and the override is audited.
    with pytest.raises(PolicyViolation) as missing:
        service.cancel(db, staff, late.id, now=late.start_at - timedelta(hours=1))
    assert missing.value.code == "reason_required"
    done = service.cancel(
        db, staff, late.id, reason="Doctor unwell", now=late.start_at - timedelta(hours=1)
    )
    assert done.status_reason == "Doctor unwell"
    assert "appointment.override" in set(db.scalars(select(AuditEvent.action)))

    # Terminal appointments cannot be changed again.
    with pytest.raises(InvalidTransition):
        service.cancel(db, patient, late.id, now=utcnow())
    with pytest.raises(InvalidTransition):
        service.cancel(
            db,
            patient,
            direct_visit(db, patient, rao, start + timedelta(days=1), status="completed").id,
        )

    # Stale form versions and early completion are refused.
    fresh = visit(40)
    with pytest.raises(ConcurrentModification):
        service.cancel(db, staff, fresh.id, expected_version=fresh.version + 1, reason="x")
    with pytest.raises(PolicyViolation) as early:
        service.set_status(
            db, staff, fresh.id, "completed", now=fresh.start_at - timedelta(minutes=1)
        )
    assert early.value.code == "too_early"
    assert (
        service.set_status(db, staff, fresh.id, "completed", now=fresh.start_at).status
        == "completed"
    )


def test_active_appointment_limit_and_follow_up_window(db: Session) -> None:
    """Patients are capped at five upcoming visits; follow-ups need a visit within 90 days."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    patient, staff = make_patient(db), make_staff(db)
    slots = _slots(db, rao)
    for index in range(5):
        direct_visit(db, patient, rao, slots[index * 8].start_at)
    with pytest.raises(PolicyViolation) as capped:
        _book(db, patient, rao, slots[60].start_at, "sixth")
    assert capped.value.code == "too_many_appointments"
    assert _book(db, staff, rao, slots[60].start_at, "by-staff", patient_id=patient.patient_id)

    # Follow-up window: exactly 90 days is accepted, one minute more is not.
    other = make_patient(db, "other@example.com", "Other Person")
    now = utcnow()
    target = _slots(db, rao, days_from=2, code="followup")[0].start_at
    inside = direct_visit(db, other, rao, now - timedelta(days=90), status="completed")
    outside = direct_visit(db, other, rao, now - timedelta(days=90, minutes=1), status="completed")
    with pytest.raises(PolicyViolation) as old:
        _book(
            db,
            other,
            rao,
            target,
            "late",
            parent_appointment_id=outside.id,
            code="followup",
            now=now,
        )
    assert old.value.code == "invalid_parent"
    booked = _book(
        db, other, rao, target, "ok", parent_appointment_id=inside.id, code="followup", now=now
    )
    assert booked.parent_appointment_id == inside.id
    with pytest.raises(PolicyViolation):  # a visit that is not yet completed is not a parent
        _book(
            db,
            other,
            rao,
            _slots(db, rao, 5, "followup")[0].start_at,
            "x",
            parent_appointment_id=direct_visit(db, other, rao, now - timedelta(days=1)).id,
            code="followup",
            now=now,
        )


def test_audit_and_outbox_commit_or_roll_back_with_the_booking(db: Session) -> None:
    """Each booking writes exactly one audit event and one notification, atomically."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    actor = make_patient(db)
    slots = _slots(db, rao)

    def counts() -> tuple[int, int, int]:
        """Count appointments, audit events and notifications.

        Returns:
            The three counts.
        """
        return (
            db.scalar(select(func.count()).select_from(Appointment)) or 0,
            db.scalar(select(func.count()).select_from(AuditEvent)) or 0,
            db.scalar(select(func.count()).select_from(Notification)) or 0,
        )

    before = counts()
    with (
        pytest.raises(RuntimeError),
        db.begin_nested(),
    ):  # a failure after the booking rolls it all back
        _book(db, actor, rao, slots[0].start_at, "rolled-back")
        raise RuntimeError("something later failed")
    assert counts() == before

    booked = _book(db, actor, rao, slots[0].start_at, "kept")
    assert counts() == (before[0] + 1, before[1] + 1, before[2] + 1)
    events = db.scalars(select(AuditEvent).where(AuditEvent.entity_id == booked.id)).all()
    assert [e.action for e in events] == ["appointment.booked"]
    note = db.scalar(select(Notification).where(Notification.appointment_id == booked.id))
    assert note and note.kind == "booked" and note.status == "pending"

    # A failed delivery never touches the appointment.
    note.status = "failed"
    note.attempts += 1
    db.flush()
    assert db.get(Appointment, booked.id).status == "confirmed"  # type: ignore[union-attr]

    # The audit log is append-only at the database level.
    with pytest.raises(DBAPIError), db.begin_nested():
        db.execute(text("UPDATE audit_event SET action = 'tampered'"))
    with pytest.raises(DBAPIError), db.begin_nested():
        db.execute(text("DELETE FROM audit_event"))

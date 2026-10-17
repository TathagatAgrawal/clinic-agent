"""Smoke test for Phase 2: seed data, slot search, booking, rescheduling and cancelling."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.auth.service import create_staff_user, register_patient
from clinic_agent.booking.errors import SlotUnavailable
from clinic_agent.booking.service import BookingService
from clinic_agent.clock import clinic_tz
from clinic_agent.db.models import AppointmentType, Doctor, Notification
from clinic_agent.scheduling.slots import SlotService
from clinic_agent.seed import seed_all

# Monday 2026-10-19, 05:30 in the clinic zone (Asia/Kolkata) when the clinic opens at 09:00.
NOW = datetime(2026, 10, 19, 0, 0, tzinfo=UTC)


def _patient_actor(db: Session, email: str) -> Actor:
    """Register a patient and return the matching actor.

    Args:
        db: Database session.
        email: Login email for the new patient.

    Returns:
        The patient's actor.
    """
    user, patient = register_patient(
        db,
        email=email,
        password="a-long-enough-password",
        full_name="Test Patient",
        date_of_birth=date(1990, 1, 1),
        phone="+91 99999 99999",
    )
    return Actor(user_id=user.id, role="patient", email=email, patient_id=patient.id)


def test_seed_find_book_reschedule_cancel(db: Session) -> None:
    """A patient can book a seeded doctor's first slot, move it, and cancel it."""
    seed_all(db, today=date(2026, 10, 19), demo_users=False)
    db.flush()
    consultation = db.scalar(select(AppointmentType).where(AppointmentType.code == "consultation"))
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Anita Rao"))
    assert consultation is not None and doctor is not None

    slots = SlotService()
    window_start = NOW + timedelta(days=2)  # Wednesday, well outside the 12h patient cutoff
    found = slots.find_slots(
        db, [doctor.id], consultation, window_start, window_start + timedelta(days=2), NOW
    )
    first, second = found[doctor.id][0], found[doctor.id][1]
    assert first.start_at.astimezone(clinic_tz()).strftime("%H:%M") == "09:00"
    assert second.start_at - first.start_at == timedelta(minutes=15)

    patient = _patient_actor(db, "pat1@example.com")
    other = _patient_actor(db, "pat2@example.com")
    service = BookingService()
    appointment = service.book(
        db,
        patient,
        patient_id=patient.patient_id,  # type: ignore[arg-type]
        doctor_id=doctor.id,
        appointment_type_id=consultation.id,
        start_at=first.start_at,
        idempotency_key="smoke-1",
        now=NOW,
    )
    assert appointment.status == "confirmed"

    # The same request again is idempotent; another patient cannot take the slot.
    again = service.book(
        db,
        patient,
        patient_id=patient.patient_id,  # type: ignore[arg-type]
        doctor_id=doctor.id,
        appointment_type_id=consultation.id,
        start_at=first.start_at,
        idempotency_key="smoke-1",
        now=NOW,
    )
    assert again.id == appointment.id
    with pytest.raises(SlotUnavailable):
        service.book(
            db,
            other,
            patient_id=other.patient_id,  # type: ignore[arg-type]
            doctor_id=doctor.id,
            appointment_type_id=consultation.id,
            start_at=first.start_at,
            idempotency_key="smoke-2",
            now=NOW,
        )

    # Move the appointment to a later slot, then cancel the new one.
    later = found[doctor.id][4]
    moved = service.reschedule(
        db,
        patient,
        appointment.id,
        new_doctor_id=doctor.id,
        new_start_at=later.start_at,
        idempotency_key="smoke-3",
        now=NOW,
    )
    assert moved.status == "confirmed" and moved.rescheduled_from_id == appointment.id
    db.refresh(appointment)
    assert appointment.status == "rescheduled"

    cancelled = service.cancel(db, patient, moved.id, now=NOW)
    assert cancelled.status == "cancelled"
    kinds = set(db.scalars(select(Notification.kind)))
    assert {"booked", "rescheduled", "cancelled"} <= kinds

    # Staff can complete a visit once it has started.
    staff_user = create_staff_user(
        db, email="desk@example.com", password="another-long-password", role="staff"
    )
    staff = Actor(user_id=staff_user.id, role="staff", email=staff_user.email)
    visit = service.book(
        db,
        staff,
        patient_id=patient.patient_id,  # type: ignore[arg-type]
        doctor_id=doctor.id,
        appointment_type_id=consultation.id,
        start_at=first.start_at,
        idempotency_key="smoke-4",
        now=NOW,
    )
    done = service.set_status(db, staff, visit.id, "completed", now=first.start_at)
    assert done.status == "completed"

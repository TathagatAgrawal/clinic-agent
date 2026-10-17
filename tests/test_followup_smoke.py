"""Smoke test for Phase 7: linked follow-up bookings and the previous doctor being unavailable."""

from __future__ import annotations

import re
import uuid
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Appointment, AppointmentType, Doctor, HandoffRequest, Patient
from clinic_agent.scheduling.leave import add_leave
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"
OFFER_LINK = re.compile(r"/book/[0-9a-f-]{36}/offers/[0-9a-f-]{36}")


def _setup(client: TestClient, db: Session) -> tuple[Patient, Doctor]:
    """Seed data and register a patient.

    Args:
        client: The test client that receives the session cookie.
        db: Database session.

    Returns:
        The patient and Dr. Rao.
    """
    seed_all(db, today=today_local(), demo_users=False)
    db.commit()
    client.post(
        "/register",
        data={
            "email": "pat@example.com",
            "password": PASSWORD,
            "full_name": "Pat Patient",
            "date_of_birth": "1990-04-02",
            "phone": "+91 98765 43210",
        },
    )
    patient = db.scalar(select(Patient))
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Anita Rao"))
    assert patient and doctor
    return patient, doctor


def _past_visit(
    db: Session, patient: Patient, doctor: Doctor, days_ago: int, status: str
) -> Appointment:
    """Insert an earlier visit directly (bookings in the past are refused by the booking service).

    Args:
        db: Database session.
        patient: The patient.
        doctor: The doctor.
        days_ago: How many days ago the visit started.
        status: The stored status, for example ``completed``.

    Returns:
        The stored appointment.
    """
    consult = db.scalar(select(AppointmentType).where(AppointmentType.code == "consultation"))
    assert consult
    start = utcnow().replace(minute=0, second=0, microsecond=0) - timedelta(days=days_ago)
    appointment = Appointment(
        id=uuid.uuid4(),
        patient_id=patient.id,
        doctor_id=doctor.id,
        appointment_type_id=consult.id,
        start_at=start,
        end_at=start + timedelta(minutes=30),
        blocked_until=start + timedelta(minutes=30),
        status=status,
        idempotency_key=f"past-{uuid.uuid4()}",
        booked_by=patient.user_id,
    )
    db.add(appointment)
    db.commit()
    return appointment


def _start_followup(client: TestClient, parent: Appointment, text: str) -> str:
    """Open the follow-up form from the appointment page, submit it and confirm the summary.

    Args:
        client: A signed-in patient client.
        parent: The completed visit.
        text: What has changed since the last visit.

    Returns:
        The path of the intake page.
    """
    started = client.post(f"/appointments/{parent.id}/followup")
    assert started.headers["location"] == f"/book?followup_of={parent.id}"
    path = client.post(
        "/book", data={"concern": text, "followup_of": str(parent.id), "notice_ack": "1"}
    ).headers["location"]
    client.post(f"{path}/confirm", data={"concern_summary": text, "symptoms": ""})
    return path


def test_linked_followup_with_previous_doctor(client: TestClient, db: Session) -> None:
    """A completed visit leads to a follow-up with the same doctor, linked to the parent."""
    patient, doctor = _setup(client, db)
    parent = _past_visit(db, patient, doctor, days_ago=5, status="completed")

    detail = client.get(f"/appointments/{parent.id}")
    assert "Book a follow-up" in detail.text
    form = client.get(f"/book?followup_of={parent.id}")
    assert "What has changed since your last visit?" in form.text
    assert "Same doctor as last time" in form.text

    path = _start_followup(client, parent, "The cough is better but I still wake up at night")
    page = client.get(path)
    assert "Your previous doctor" in page.text and "Dr. Anita Rao" in page.text
    assert "Follow-up to your visit" in page.text
    links = list(dict.fromkeys(OFFER_LINK.findall(page.text)))
    assert links
    booked = client.post(f"{links[0]}/book")
    assert booked.status_code == 303

    db.expire_all()
    followup = db.scalar(select(Appointment).where(Appointment.parent_appointment_id == parent.id))
    assert followup is not None and followup.doctor_id == doctor.id
    assert followup.status == "confirmed" and followup.intake_id is not None
    kind = db.get(AppointmentType, followup.appointment_type_id)
    assert kind is not None and kind.is_followup and kind.duration_minutes == 15
    assert "Follow-up to" in client.get(booked.headers["location"]).text
    assert "Follow-up booked" in client.get(f"/appointments/{parent.id}").text


def test_ineligible_followups_are_refused(client: TestClient, db: Session) -> None:
    """Old, unfinished or foreign visits cannot be followed up."""
    patient, doctor = _setup(client, db)
    old = _past_visit(db, patient, doctor, days_ago=120, status="completed")
    unfinished = _past_visit(db, patient, doctor, days_ago=2, status="confirmed")

    assert "Book a follow-up" not in client.get(f"/appointments/{old.id}").text
    for visit in (old, unfinished):
        response = client.post(f"/appointments/{visit.id}/followup")
        assert response.headers["location"] == "/book?msg=followup_not_available"
    page = client.get("/book?msg=followup_not_available")
    assert "not eligible for a follow-up" in page.text

    submitted = client.post(
        "/book",
        data={
            "concern": "Still coughing after the last visit",
            "followup_of": str(old.id),
            "notice_ack": "1",
        },
    )
    assert submitted.status_code == 400 and "follow-up needs a completed" in submitted.text

    # Someone else's visit is simply not found.
    client.post("/logout")
    client.post(
        "/register",
        data={
            "email": "other@example.com",
            "password": PASSWORD,
            "full_name": "Other Person",
            "date_of_birth": "1985-01-01",
            "phone": "+91 91111 11111",
        },
    )
    stolen = client.post(
        "/book",
        data={"concern": "Still coughing", "followup_of": str(old.id), "notice_ack": "1"},
    )
    assert stolen.status_code == 404


def test_previous_doctor_unavailable_then_nobody(client: TestClient, db: Session) -> None:
    """Without the previous doctor the patient sees alternatives; with none, reception is told."""
    patient, doctor = _setup(client, db)
    parent = _past_visit(db, patient, doctor, days_ago=5, status="completed")
    now = utcnow()
    add_leave(
        db, Actor.system(), doctor_id=doctor.id, start_at=now, end_at=now + timedelta(days=40)
    )
    db.commit()

    path = _start_followup(client, parent, "The cough is better but I still wake up at night")
    page = client.get(path)
    assert "your previous doctor, has no openings soon" in page.text
    assert "Dr. Rahul Mehta" in page.text
    # Dr. Rao appears only in the notice, never as an offered doctor.
    assert page.text.count("Dr. Anita Rao") == 1

    other = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Rahul Mehta"))
    assert other
    add_leave(db, Actor.system(), doctor_id=other.id, start_at=now, end_at=now + timedelta(days=40))
    db.commit()
    path2 = _start_followup(client, parent, "Still coughing at night after the last visit")
    assert "receptionist will contact you" in client.get(path2).text
    handoff = db.scalar(select(HandoffRequest).where(HandoffRequest.reason == "followup_no_slots"))
    assert handoff is not None

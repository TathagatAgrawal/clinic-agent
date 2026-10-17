"""Smoke test for Phase 3: staff books for a patient, the patient sees and cancels it."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.service import create_staff_user
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Appointment, AppointmentType, Doctor, Patient
from clinic_agent.main import create_app
from clinic_agent.scheduling.slots import SlotService
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"


def test_staff_books_patient_sees_reschedules_and_cancels(client: TestClient, db: Session) -> None:
    """Staff book a visit for a patient; the patient views it, moves it, and cancels it."""
    seed_all(db, today=today_local(), demo_users=False)
    create_staff_user(db, email="desk@example.com", password=PASSWORD, role="staff")
    db.commit()

    # Patient registers through the UI.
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
    client.post("/logout")
    patient_id = db.scalar(select(Patient.id))
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Anita Rao"))
    consult = db.scalar(select(AppointmentType).where(AppointmentType.code == "consultation"))
    assert patient_id and doctor and consult

    # Pick a slot well outside the 12 hour patient cutoff.
    now = utcnow()
    later = SlotService().find_slots(
        db, [doctor.id], consult, now + timedelta(days=3), now + timedelta(days=6), now
    )[doctor.id]
    assert len(later) > 3

    with TestClient(create_app(), follow_redirects=False) as staff:
        login = staff.post("/login", data={"email": "desk@example.com", "password": PASSWORD})
        assert login.headers["location"] == "/staff"
        assert staff.get("/staff").status_code == 200
        assert staff.get("/staff/schedule").status_code == 200
        assert staff.get("/staff/patients?q=Pat").status_code == 200
        assert staff.get(f"/staff/appointments/new?patient_id={patient_id}").status_code == 200
        booked = staff.post(
            "/staff/appointments/new",
            data={
                "patient_id": str(patient_id),
                "doctor_id": str(doctor.id),
                "type_code": "consultation",
                "start_at": later[0].start_at.isoformat(),
                "key": "smoke-key",
            },
        )
        assert booked.status_code == 303
        detail = staff.get(booked.headers["location"])
        assert detail.status_code == 200 and "Pat Patient" in detail.text
        assert "appointment.booked" in detail.text

    # The patient sees it, with a notice, and can reschedule and cancel it.
    client.post("/login", data={"email": "pat@example.com", "password": PASSWORD})
    assert "Dr. Anita Rao" in client.get("/appointments").text
    assert "confirmed" in client.get("/notices").text.lower()
    appointment = db.scalar(select(Appointment).where(Appointment.patient_id == patient_id))
    assert appointment is not None
    page = client.get(f"/appointments/{appointment.id}/reschedule")
    assert page.status_code == 200
    offer_path = next(
        part
        for part in page.text.split('"')
        if part.startswith(f"/appointments/{appointment.id}/reschedule/")
    )
    assert client.get(offer_path).status_code == 200
    moved = client.post(offer_path)
    assert moved.status_code == 303 and "notice=rescheduled" in moved.headers["location"]
    new_path = moved.headers["location"].split("?")[0]
    cancelled = client.post(f"{new_path}/cancel", data={"reason": "plans changed"})
    assert cancelled.status_code == 303
    assert "Cancelled" in client.get(new_path).text

    # Another patient's appointment is invisible.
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
    assert client.get(f"/appointments/{appointment.id}").status_code == 404

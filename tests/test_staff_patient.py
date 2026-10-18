"""Tests for the staff patient page."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.clock import utcnow
from clinic_agent.db.models import AuditEvent
from tests.helpers import (
    direct_visit,
    doctor_named,
    login,
    make_patient,
    make_staff,
    new_client,
    seeded,
)


def test_staff_patient_page_shows_details_and_history(db: Session) -> None:
    """Staff see a patient's details and history counts, and the viewing is audited."""
    seeded(db)
    make_staff(db)
    patient = make_patient(db, "history@example.com", "Hana History")
    rao = doctor_named(db, "Dr. Anita Rao")
    direct_visit(db, patient, rao, utcnow() - timedelta(days=9), status="completed")
    direct_visit(db, patient, rao, utcnow() - timedelta(days=5), status="no_show")
    direct_visit(db, patient, rao, utcnow() + timedelta(days=4))
    db.commit()

    staff = new_client()
    login(staff, "desk@example.com")
    page = staff.get(f"/staff/patients/{patient.patient_id}")
    assert page.status_code == 200
    for expected in ("Hana History", "history@example.com", "1 completed", "1 no-show"):
        assert expected in page.text
    assert "Upcoming appointments" in page.text and "Past appointments" in page.text
    assert db.scalar(select(AuditEvent.id).where(AuditEvent.action == actions.PATIENT_VIEWED))
    assert staff.get("/staff/patients/00000000-0000-0000-0000-000000000009").status_code == 404


def test_patients_cannot_open_the_staff_patient_page(db: Session) -> None:
    """A signed-in patient is refused the staff patient page."""
    seeded(db)
    patient = make_patient(db, "history@example.com", "Hana History")
    client = new_client()
    login(client, "history@example.com")
    assert client.get(f"/staff/patients/{patient.patient_id}").status_code == 403

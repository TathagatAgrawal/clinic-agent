"""Tests for doctor details in pickers, offers and the doctors page."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.admin import service as admin_service
from clinic_agent.admin.service import DoctorInput
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Specialty
from clinic_agent.directory.service import active_cards, doctor_labels, language_names
from tests.helpers import (
    direct_visit,
    doctor_named,
    login,
    make_patient,
    make_staff,
    new_client,
    seeded,
)


def test_labels_and_language_names(db: Session) -> None:
    """Picker labels carry the specialties; language codes become names."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    assert (
        doctor_labels(db)[rao.id].startswith("Dr. Anita Rao, ")
        and " – " in doctor_labels(db)[rao.id]
    )
    assert language_names(["en", "hi", "xx"]) == "English, Hindi, xx"


def test_patient_pickers_and_doctors_page_show_details(db: Session) -> None:
    """The preferred-doctor dropdown names specialties and the doctors page can pre-select."""
    seeded(db)
    make_patient(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    label = doctor_labels(db)[rao.id]
    client = new_client()
    login(client, "pat@example.com")
    assert label in client.get("/book").text

    page = client.get("/doctors")
    assert page.status_code == 200
    assert "Dr. Anita Rao" in page.text and "years of experience" in page.text
    assert f"/book?doctor_id={rao.id}" in page.text
    assert f'value="{rao.id}" selected' in client.get(f"/book?doctor_id={rao.id}").text


def test_doctors_page_hides_inactive_doctors_and_staff_get_no_book_button(db: Session) -> None:
    """Inactive doctors are not listed, and staff see the page without patient booking links."""
    seeded(db)
    admin = make_staff(db, "boss@example.com", role="admin")
    rao = doctor_named(db, "Dr. Anita Rao")
    specialty = db.scalars(select(Specialty)).first()
    assert specialty is not None
    data = DoctorInput(
        display_name=rao.display_name,
        focus_text=rao.focus_text,
        specialty_ids=[specialty.id],
        primary_specialty_id=specialty.id,
        is_active=False,
    )
    admin_service.update_doctor(db, admin, rao.id, data)
    db.commit()
    assert rao.id not in [card.doctor.id for card in active_cards(db)]
    client = new_client()
    login(client, "boss@example.com")
    page = client.get("/doctors")
    assert page.status_code == 200
    assert "Dr. Anita Rao" not in page.text and "/book?doctor_id" not in page.text


def test_staff_pages_label_doctors_and_home_shows_next_visit(db: Session) -> None:
    """Staff pickers show specialties, and the patient home page shows the next appointment."""
    seeded(db)
    make_staff(db)
    patient = make_patient(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    direct_visit(db, patient, rao, utcnow() + timedelta(days=3))
    db.commit()
    label = doctor_labels(db)[rao.id]

    staff = new_client()
    login(staff, "desk@example.com")
    assert label in staff.get(f"/staff/appointments/new?patient_id={patient.patient_id}").text
    assert label in staff.get("/staff/schedule").text

    pat = new_client()
    login(pat, "pat@example.com")
    home = pat.get("/").text
    assert "Your next appointment" in home and label in home
    assert "Emergencies" in home

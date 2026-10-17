"""Smoke tests: slots that clash with the patient's own visits are never offered."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.clock import utcnow
from clinic_agent.db.models import Appointment, AppointmentType, Doctor, Patient, SlotOffer
from clinic_agent.scheduling.conflicts import overlaps
from clinic_agent.scheduling.slots import SlotService
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"
OFFER_LINK = re.compile(r"/book/[0-9a-f-]{36}/offers/[0-9a-f-]{36}")
CONCERN = "A dry cough for the last week that is worse at night"


def _setup(client: TestClient, db: Session) -> tuple[Patient, AppointmentType]:
    """Seed data and register a patient.

    Args:
        client: The test client that receives the session cookie.
        db: Database session.

    Returns:
        The patient and the consultation appointment type.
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
    consult = db.scalar(select(AppointmentType).where(AppointmentType.code == "consultation"))
    assert patient and consult
    return patient, consult


def _visit(db: Session, patient: Patient, doctor_name: str, start: datetime) -> Appointment:
    """Give the patient a confirmed 30 minute visit with another doctor.

    Args:
        db: Database session.
        patient: The patient.
        doctor_name: The other doctor's display name.
        start: The visit start.

    Returns:
        The stored appointment.
    """
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == doctor_name))
    consult = db.scalar(select(AppointmentType).where(AppointmentType.code == "consultation"))
    assert doctor and consult
    appointment = Appointment(
        id=uuid.uuid4(),
        patient_id=patient.id,
        doctor_id=doctor.id,
        appointment_type_id=consult.id,
        start_at=start,
        end_at=start + timedelta(minutes=30),
        blocked_until=start + timedelta(minutes=30),
        status="confirmed",
        idempotency_key=f"clash-{uuid.uuid4()}",
        booked_by=patient.user_id,
    )
    db.add(appointment)
    db.commit()
    return appointment


def test_clashing_slots_are_never_offered(client: TestClient, db: Session) -> None:
    """The slot search and the matching offers skip times overlapping the patient's own visit."""
    patient, consult = _setup(client, db)
    rao = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Anita Rao"))
    mehta = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Rahul Mehta"))
    assert rao and mehta
    now = utcnow()
    service = SlotService()
    window = (now, now + timedelta(days=7))
    free = service.find_slots(db, [rao.id, mehta.id], consult, *window, now)
    earliest = min(slot.start_at for slots in free.values() for slot in slots)
    visit = _visit(db, patient, "Dr. Arjun Singh", earliest)

    # Without the patient the clashing times are listed; with the patient they are not.
    both = [rao.id, mehta.id]
    starts = {s.start_at for doctor in both for s in free[doctor]}
    aware = service.find_slots(db, both, consult, *window, now, patient_id=patient.id)
    aware_starts = {s.start_at for doctor in both for s in aware[doctor]}
    step = timedelta(minutes=15)
    for clash in (earliest, earliest + step):  # both overlap the 30 minute visit
        assert clash in starts and clash not in aware_starts
    after = earliest + timedelta(minutes=30)  # starts exactly when the visit ends: no overlap
    assert after in starts and after in aware_starts

    # Ignoring the visit (as when it is the appointment being rescheduled) restores the times.
    restored = service.find_slots(
        db,
        both,
        consult,
        *window,
        now,
        patient_id=patient.id,
        exclude_appointment_ids={visit.id},
    )
    assert earliest in {s.start_at for doctor in both for s in restored[doctor]}

    # The full intake flow offers nothing that overlaps the visit.
    response = client.post("/book", data={"concern": CONCERN, "notice_ack": "1"})
    path = response.headers["location"]
    client.post(f"{path}/confirm", data={"concern_summary": CONCERN, "symptoms": ""})
    db.expire_all()
    offers = db.scalars(select(SlotOffer).where(SlotOffer.status == "open")).all()
    assert offers
    for offer in offers:
        assert not overlaps(
            [(visit.start_at, visit.end_at)], offer.start_at, offer.start_at + timedelta(minutes=30)
        )


def test_stale_offer_recovers_instead_of_failing(client: TestClient, db: Session) -> None:
    """An offer that starts clashing after it was shown is replaced, not reported as an error."""
    patient, _ = _setup(client, db)
    path = client.post("/book", data={"concern": CONCERN, "notice_ack": "1"}).headers["location"]
    client.post(f"{path}/confirm", data={"concern_summary": CONCERN, "symptoms": ""})
    page = client.get(path)
    links = list(dict.fromkeys(OFFER_LINK.findall(page.text)))
    assert links
    first = db.get(SlotOffer, links[0].rsplit("/", 1)[1])
    assert first is not None

    # The patient (or reception) books something else over the first offered time.
    _visit(db, patient, "Dr. Arjun Singh", first.start_at)

    # Confirming the stale offer re-offers with a clear message, with no error page.
    attempt = client.post(f"{links[0]}/book")
    assert attempt.status_code == 303 and "msg=clash" in attempt.headers["location"]
    fresh = client.get(attempt.headers["location"])
    assert "overlaps another appointment" in fresh.text
    new_links = list(dict.fromkeys(OFFER_LINK.findall(fresh.text)))
    assert new_links and links[0] not in new_links
    assert len(db.scalars(select(Appointment).where(Appointment.status == "confirmed")).all()) == 1

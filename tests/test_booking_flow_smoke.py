"""Smoke test for Phase 5: from the intake form to a confirmed booking, with real matching."""

from __future__ import annotations

import re
from datetime import date

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.auth.service import register_patient
from clinic_agent.booking.service import BookingService
from clinic_agent.db.models import Appointment, RoutingDecision, SlotOffer
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"
OFFER_LINK = re.compile(r"/book/[0-9a-f-]{36}/offers/[0-9a-f-]{36}")


def _submit_and_confirm(client: TestClient, concern: str) -> str:
    """Submit the form, confirm the generated summary and return the intake's page path.

    Args:
        client: A signed-in patient client.
        concern: The concern text.

    Returns:
        The path of the intake page (``/book/<id>``).
    """
    response = client.post("/book", data={"concern": concern, "notice_ack": "1"})
    path = response.headers["location"]
    client.post(
        f"{path}/confirm", data={"concern_summary": concern, "symptoms": "", "doctor_id": ""}
    )
    return path


def test_form_to_confirmed_booking_and_slot_taken(client: TestClient, db: Session) -> None:
    """A patient is matched to the right specialist, books an offer, and handles a lost slot."""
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

    # An orthopedic concern is routed to the orthopedic surgeon with up to three real options.
    path = _submit_and_confirm(client, "Knee pain when I climb stairs for the last two weeks")
    page = client.get(path)
    assert page.status_code == 200 and "Choose a time" in page.text
    assert "Dr. Arjun Singh" in page.text
    links = list(dict.fromkeys(OFFER_LINK.findall(page.text)))
    assert 1 <= len(links) <= 3
    decision = db.scalar(select(RoutingDecision))
    assert decision is not None and decision.outcome == "matched"

    # Reviewing, then confirming, books the slot and shows it in the appointment list.
    assert "Confirm booking" in client.get(links[0]).text
    booked = client.post(f"{links[0]}/book")
    assert booked.status_code == 303 and "notice=booked" in booked.headers["location"]
    detail = client.get(booked.headers["location"])
    assert "Dr. Arjun Singh" in detail.text and "no email or text reminders" in detail.text.lower()
    assert "Dr. Arjun Singh" in client.get("/appointments").text
    again = client.post(f"{links[0]}/book")  # a repeated click does not create a second booking
    assert again.headers["location"] == booked.headers["location"]
    assert len(db.scalars(select(Appointment)).all()) == 1

    # A second request: another patient grabs the first offered slot before it is confirmed.
    path2 = _submit_and_confirm(client, "Sharp lower back pain after lifting heavy boxes at work")
    links2 = list(dict.fromkeys(OFFER_LINK.findall(client.get(path2).text)))
    offer_id = links2[0].rsplit("/", 1)[1]
    db.expire_all()
    offer = db.get(SlotOffer, offer_id)
    assert offer is not None
    user, patient = register_patient(
        db,
        email="rival@example.com",
        password=PASSWORD,
        full_name="Rival Patient",
        date_of_birth=date(1985, 1, 1),
        phone="+91 91111 11111",
    )
    rival = Actor(user.id, "patient", user.email, patient.id)
    BookingService().book(
        db,
        rival,
        patient_id=patient.id,
        doctor_id=offer.doctor_id,
        appointment_type_id=offer.appointment_type_id,
        start_at=offer.start_at,
        idempotency_key="rival-1",
    )
    db.commit()
    lost = client.post(f"{links2[0]}/book")
    assert lost.status_code == 303 and "slot_taken" in lost.headers["location"]
    fresh = client.get(lost.headers["location"])
    assert "just taken" in fresh.text and OFFER_LINK.search(fresh.text)

    # "Show different times" returns a different set.
    before = set(OFFER_LINK.findall(fresh.text))
    client.post(f"{path2}/more-times")
    after = set(OFFER_LINK.findall(client.get(path2).text))
    assert after and after != before

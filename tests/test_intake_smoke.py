"""Smoke test for Phase 4: the intake form, clarification, confirmation and red-flag handoff."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.service import create_staff_user
from clinic_agent.db.models import HandoffRequest, Intake
from clinic_agent.main import create_app
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local

PASSWORD = "a-long-enough-password"


def _register(client: TestClient, email: str = "pat@example.com") -> None:
    """Register and sign in a patient through the UI.

    Args:
        client: The test client whose cookie jar receives the session.
        email: The patient's email.
    """
    client.post(
        "/register",
        data={
            "email": email,
            "password": PASSWORD,
            "full_name": "Pat Patient",
            "date_of_birth": "1990-04-02",
            "phone": "+91 98765 43210",
        },
    )


def test_intake_flow_and_red_flag_handoff(client: TestClient, db: Session) -> None:
    """A normal request reaches a confirmed summary; a red-flag request reaches the staff queue."""
    seed_all(db, today=today_local(), demo_users=False)
    create_staff_user(db, email="desk@example.com", password=PASSWORD, role="staff")
    db.commit()
    _register(client)

    # The form requires the notice acknowledgement the first time.
    page = client.get("/book")
    assert page.status_code == 200 and "notice_ack" in page.text
    blocked = client.post("/book", data={"concern": "A dry cough for the last week at night"})
    assert blocked.status_code == 400

    # A clear description goes straight to the summary, and the notice is not asked again.
    response = client.post(
        "/book",
        data={
            "concern": "A dry cough for the last week that is worse at night",
            "duration_bucket": "4-7_days",
            "days": ["mon", "tue"],
            "parts": ["morning"],
            "notice_ack": "1",
        },
    )
    assert response.status_code == 303
    path = response.headers["location"]
    assert "dry cough" in client.get(path).text
    assert "notice_ack" not in client.get("/book").text
    confirmed = client.post(
        f"{path}/confirm",
        data={
            "concern_summary": "A dry cough for a week, worse at night",
            "symptoms": "dry cough, worse at night",
            "duration_bucket": "4-7_days",
            "days": ["mon", "tue"],
            "parts": ["morning"],
        },
    )
    assert confirmed.status_code == 303
    intake = db.scalar(select(Intake).order_by(Intake.created_at))
    db.refresh(intake)
    assert intake.status == "offers_ready" and intake.symptoms == ["dry cough", "worse at night"]

    # A very short description triggers the fixed clarification question, which can be skipped.
    short = client.post("/book", data={"concern": "stomach pain"})
    short_path = short.headers["location"]
    assert "One more question" in client.get(short_path).text
    client.post(f"{short_path}/clarify", data={"action": "answer", "answer": "Lower right side"})
    assert "Check your request" in client.get(short_path).text

    # Red-flag text stops routine booking and creates an urgent handoff.
    urgent = client.post("/book", data={"concern": "I have crushing chest pain and can't breathe"})
    urgent_path = urgent.headers["location"]
    page = client.get(urgent_path)
    assert "urgent" in page.text.lower() and "112" in page.text
    handoff = db.scalar(select(HandoffRequest))
    assert handoff is not None and handoff.reason == "urgent_flag"

    # Staff can see and resolve it.
    with TestClient(create_app(), follow_redirects=False) as staff:
        staff.post("/login", data={"email": "desk@example.com", "password": PASSWORD})
        assert "Pat Patient" in staff.get("/staff/handoffs").text
        detail = staff.get(f"/staff/handoffs/{handoff.id}")
        assert detail.status_code == 200 and "Patient's own words" not in detail.text
        assert "Patient's own words" in staff.get(f"/staff/handoffs/{handoff.id}?wording=1").text
        no_note = staff.post(f"/staff/handoffs/{handoff.id}", data={"action": "resolve"})
        assert no_note.status_code == 400
        done = staff.post(
            f"/staff/handoffs/{handoff.id}", data={"action": "resolve", "note": "Called patient"}
        )
        assert done.status_code == 303
    db.refresh(handoff)
    assert handoff.status == "resolved"

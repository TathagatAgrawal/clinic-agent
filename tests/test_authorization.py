"""Authorization tests: a route-by-role matrix and cross-patient isolation."""

from __future__ import annotations

import re

from fastapi.routing import APIRoute
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.booking.service import BookingService
from clinic_agent.clock import utcnow
from clinic_agent.db.models import SlotOffer
from clinic_agent.main import ROUTERS
from clinic_agent.scheduling.slots import SlotService
from tests.helpers import (
    CsrfClient,
    appointment_type,
    direct_visit,
    doctor_named,
    login,
    make_patient,
    make_staff,
    new_client,
    seeded,
)

FAKE_ID = "00000000-0000-0000-0000-000000000001"
PUBLIC = {"/login", "/register", "/healthz", "/logout"}  # logout is idempotent for anyone
OFFER_LINK = re.compile(r"/book/[0-9a-f-]{36}/offers/[0-9a-f-]{36}")


def audience(path: str) -> str:
    """Classify a route by who may use it.

    Args:
        path: The route path template.

    Returns:
        ``public``, ``any`` (any signed-in user), ``staff``, ``admin`` or ``patient``.

    Raises:
        AssertionError: If the route has not been classified, so new routes cannot slip in
            without a deliberate access decision.
    """
    if path in PUBLIC:
        return "public"
    if path in ("/", "/doctors"):
        return "any"
    if path == "/admin" or path.startswith("/admin/"):
        return "admin"
    if path == "/staff" or path.startswith("/staff/"):
        return "staff"
    if path.startswith(("/book", "/appointments", "/notices")):
        return "patient"
    raise AssertionError(f"route {path} has no access classification in this test")


def is_blocked(response) -> bool:  # noqa: ANN001
    """Tell whether a response is an access refusal (login redirect or 403).

    Args:
        response: The HTTP response.

    Returns:
        True for a redirect to the login page or a 403.
    """
    redirect = response.status_code in (303, 307) and response.headers["location"].startswith(
        "/login"
    )
    return redirect or response.status_code == 403


def test_every_route_enforces_its_audience(db: Session) -> None:
    """Anonymous, patient and staff users can reach exactly the routes meant for them."""
    make_patient(db)
    make_staff(db)
    make_staff(db, "boss@example.com", role="admin")
    anonymous, patient, staff, admin = new_client(), new_client(), new_client(), new_client()
    login(patient, "pat@example.com")
    login(staff, "desk@example.com")
    login(admin, "boss@example.com")

    routes = [r for router in ROUTERS for r in router.routes if isinstance(r, APIRoute)]
    assert len(routes) >= 43
    checked = 0
    for route in routes:
        if route.path == "/logout":  # always redirects to the login page; covered in test_security
            continue
        path = re.sub(r"\{[^}]+\}", FAKE_ID, route.path)
        who = audience(route.path)
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            outcome = {
                name: is_blocked(client.request(method, path, data={}))
                for name, client in (
                    ("anon", anonymous),
                    ("patient", patient),
                    ("staff", staff),
                    ("admin", admin),
                )
            }
            label = f"{method} {route.path}"
            expected = {
                "public": {"anon": False, "patient": False, "staff": False, "admin": False},
                "any": {"anon": True, "patient": False, "staff": False, "admin": False},
                "staff": {"anon": True, "patient": True, "staff": False, "admin": False},
                "admin": {"anon": True, "patient": True, "staff": True, "admin": False},
                "patient": {"anon": True, "patient": False, "staff": True, "admin": True},
            }[who]
            assert outcome == expected, f"{label}: expected blocked={expected}, got {outcome}"
            checked += 1
    assert checked >= 42


def test_patients_cannot_touch_each_others_records(db: Session) -> None:
    """Another patient's appointments, requests, offers and notices are invisible (404)."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    alice = make_patient(db, "alice@example.com", "Alice")
    make_patient(db, "bob@example.com", "Bob")
    now = utcnow()
    from datetime import timedelta

    slots = SlotService().find_slots(
        db, [rao.id], appointment_type(db), now + timedelta(days=4), now + timedelta(days=8), now
    )[rao.id]
    booked = BookingService().book(
        db,
        alice,
        patient_id=alice.patient_id,  # type: ignore[arg-type]
        doctor_id=rao.id,
        appointment_type_id=appointment_type(db).id,
        start_at=slots[0].start_at,
        idempotency_key="alice-1",
    )
    completed = direct_visit(db, alice, rao, now - timedelta(days=3), status="completed")
    db.commit()

    a, b = new_client(), new_client()
    login(a, "alice@example.com")
    login(b, "bob@example.com")
    concern = "A dry cough for the last week that is worse at night"
    path = a.post("/book", data={"concern": concern, "notice_ack": "1"}).headers["location"]
    a.post(f"{path}/confirm", data={"concern_summary": concern, "symptoms": ""})
    offer_link = OFFER_LINK.findall(a.get(path).text)[0]
    offer_id = offer_link.rsplit("/", 1)[1]
    assert db.scalar(select(SlotOffer.id).where(SlotOffer.id == offer_id))

    own = {
        "alice sees her appointment": a.get(f"/appointments/{booked.id}").status_code,
        "alice sees her request": a.get(path).status_code,
        "alice sees her offer": a.get(offer_link).status_code,
    }
    assert set(own.values()) == {200}

    attempts: list[tuple[str, str]] = [
        ("GET", f"/appointments/{booked.id}"),
        ("GET", f"/appointments/{booked.id}/cancel"),
        ("POST", f"/appointments/{booked.id}/cancel"),
        ("GET", f"/appointments/{booked.id}/reschedule"),
        ("GET", f"/appointments/{completed.id}"),
        ("POST", f"/appointments/{completed.id}/followup"),
        ("GET", path),
        ("POST", f"{path}/confirm"),
        ("POST", f"{path}/clarify"),
        ("POST", f"{path}/handoff"),
        ("POST", f"{path}/more-times"),
        ("GET", offer_link),
        ("POST", f"{offer_link}/book"),
    ]
    for method, url in attempts:
        response = b.request(
            method, url, data={"concern_summary": "x", "action": "skip", "reason": "x"}
        )
        assert response.status_code == 404, f"{method} {url} -> {response.status_code}"

    stolen = b.post(
        "/book",
        data={"concern": "Still coughing", "followup_of": str(completed.id), "notice_ack": "1"},
    )
    assert stolen.status_code == 404
    assert (
        "No notices yet" in b.get("/notices").text
        and "No notices yet" not in a.get("/notices").text
    )
    assert "Alice" not in b.get("/appointments").text
    assert db.get(SlotOffer, offer_id).status == "open"  # type: ignore[union-attr]
    assert isinstance(b, CsrfClient)

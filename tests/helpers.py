"""Shared test helpers: a browser-like client that handles CSRF tokens."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta
from typing import Any

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.auth.service import create_staff_user, register_patient
from clinic_agent.db.models import Appointment, AppointmentType, Doctor
from clinic_agent.main import create_app
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local
from clinic_agent.web.csrf import CSRF_COOKIE, CSRF_HEADER, SAFE_METHODS, expected_token

PASSWORD = "a-long-enough-password"


class CsrfClient(TestClient):
    """A test client that, like a browser, obtains the CSRF cookie and sends the matching token."""

    def request(self, method: str, url: Any, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
        """Send a request, adding the CSRF header to non-safe methods unless one is supplied.

        Args:
            method: HTTP method.
            url: Request URL.
            **kwargs: Passed through to the underlying client.

        Returns:
            The response.
        """
        if method.upper() not in SAFE_METHODS:
            if CSRF_COOKIE not in self.cookies:
                super().request("GET", "/healthz")  # any response issues the cookie
            headers = dict(kwargs.pop("headers", None) or {})
            headers.setdefault(CSRF_HEADER, expected_token(str(self.cookies[CSRF_COOKIE])))
            kwargs["headers"] = headers
        return super().request(method, url, **kwargs)


def new_client() -> CsrfClient:
    """Create an independent browser-like client (its own cookie jar) for the application.

    Returns:
        A client that does not follow redirects automatically.
    """
    return CsrfClient(create_app(), follow_redirects=False)


def make_patient(db: Session, email: str = "pat@example.com", name: str = "Pat Patient") -> Actor:
    """Register a patient through the service layer and commit.

    Args:
        db: Database session.
        email: Login email.
        name: Full name.

    Returns:
        The patient's actor.
    """
    user, patient = register_patient(
        db,
        email=email,
        password=PASSWORD,
        full_name=name,
        date_of_birth=date(1990, 4, 2),
        phone="+91 98765 43210",
    )
    db.commit()
    return Actor(user.id, "patient", user.email, patient.id)


def make_staff(db: Session, email: str = "desk@example.com", role: str = "staff") -> Actor:
    """Create a staff account through the service layer and commit.

    Args:
        db: Database session.
        email: Login email.
        role: ``staff`` or ``admin``.

    Returns:
        The staff member's actor.
    """
    user = create_staff_user(db, email=email, password=PASSWORD, role=role)
    db.commit()
    return Actor(user.id, role, user.email)


def seeded(db: Session) -> None:
    """Load the reference data (doctors, hours, specialties) and commit.

    Args:
        db: Database session.
    """
    seed_all(db, today=today_local(), demo_users=False)
    db.commit()


def doctor_named(db: Session, name: str) -> Doctor:
    """Find a seeded doctor by display name.

    Args:
        db: Database session.
        name: The display name, for example ``Dr. Anita Rao``.

    Returns:
        The doctor.
    """
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == name))
    assert doctor is not None
    return doctor


def appointment_type(db: Session, code: str = "consultation") -> AppointmentType:
    """Find an appointment type by code.

    Args:
        db: Database session.
        code: ``consultation`` or ``followup``.

    Returns:
        The appointment type.
    """
    found = db.scalar(select(AppointmentType).where(AppointmentType.code == code))
    assert found is not None
    return found


def direct_visit(
    db: Session,
    actor: Actor,
    doctor: Doctor,
    start: datetime,
    *,
    status: str = "confirmed",
    minutes: int = 30,
    code: str = "consultation",
) -> Appointment:
    """Insert an appointment directly, bypassing booking rules (to arrange past or edge cases).

    Args:
        db: Database session.
        actor: The patient the visit belongs to.
        doctor: The doctor.
        start: Visit start.
        status: Stored status.
        minutes: Visit length.
        code: Appointment type code.

    Returns:
        The stored appointment (committed).
    """
    assert actor.user_id and actor.patient_id
    visit = Appointment(
        id=uuid.uuid4(),
        patient_id=actor.patient_id,
        doctor_id=doctor.id,
        appointment_type_id=appointment_type(db, code).id,
        start_at=start,
        end_at=start + timedelta(minutes=minutes),
        blocked_until=start + timedelta(minutes=minutes),
        status=status,
        idempotency_key=f"direct-{uuid.uuid4()}",
        booked_by=actor.user_id,
    )
    db.add(visit)
    db.commit()
    return visit


def login(client: CsrfClient, email: str, password: str = PASSWORD) -> None:
    """Sign a client in through the login form.

    Args:
        client: The browser-like client.
        email: Login email.
        password: Password.
    """
    response = client.post("/login", data={"email": email, "password": password})
    assert response.status_code == 303, response.text

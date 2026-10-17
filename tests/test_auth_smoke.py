"""Smoke test for Phase 1: register, sign in, and reach role-gated pages."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from clinic_agent.auth.service import create_staff_user

REGISTRATION = {
    "email": "pat@example.com",
    "password": "a-long-enough-password",
    "full_name": "Pat Patient",
    "date_of_birth": "1990-04-02",
    "phone": "+91 98765 43210",
}


def test_patient_register_login_and_role_gating(client: TestClient, db: Session) -> None:
    """A patient can register and see the home page but not the staff dashboard; staff can."""
    assert client.get("/").status_code == 303  # not signed in -> login

    response = client.post("/register", data=REGISTRATION)
    assert response.status_code == 303
    assert client.get("/").status_code == 200
    assert client.get("/staff").status_code == 403

    client.post("/logout")
    assert client.get("/").status_code == 303

    create_staff_user(db, email="desk@example.com", password="another-long-password", role="staff")
    db.commit()
    login = client.post(
        "/login", data={"email": "desk@example.com", "password": "another-long-password"}
    )
    assert login.status_code == 303 and login.headers["location"] == "/staff"
    assert client.get("/staff").status_code == 200

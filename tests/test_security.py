"""Edge-case tests for security hardening: CSRF, lockout, rate limits, headers and sessions."""

from __future__ import annotations

import re
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from clinic_agent.auth.service import MAX_FAILED_LOGINS, authenticate
from clinic_agent.auth.sessions import COOKIE_NAME, create_session, resolve_session
from clinic_agent.clock import utcnow
from clinic_agent.config import Settings, validate_for_environment
from clinic_agent.db.models import AuditEvent, UserAccount, UserSession
from clinic_agent.db.retry import retry_transaction
from clinic_agent.main import create_app
from clinic_agent.web.ratelimit import RateLimited, RateLimiter
from tests.helpers import PASSWORD, CsrfClient, login, make_patient, make_staff, new_client

TOKEN = re.compile(r'name="csrf_token" value="([0-9a-f]+)"')


def test_csrf_token_is_required_and_forms_carry_it(client: CsrfClient, db: Session) -> None:
    """Posts without a valid token are refused; every POST form in rendered pages has one."""
    make_patient(db)
    plain = TestClient(create_app(), follow_redirects=False)  # no automatic token header
    data = {"email": "pat@example.com", "password": PASSWORD}

    assert plain.post("/login", data=data).status_code == 403  # no cookie, no token
    page = plain.get("/login")
    token = TOKEN.search(page.text)
    assert token and "clinic_csrf" in plain.cookies
    assert plain.post("/login", data={**data, "csrf_token": "0" * 64}).status_code == 403
    assert plain.post("/login", data=data).status_code == 403  # cookie but no token
    ok = plain.post("/login", data={**data, "csrf_token": token.group(1)})
    assert ok.status_code == 303  # signed in

    # Another browser's token does not work with this browser's cookie.
    other = TestClient(create_app(), follow_redirects=False)
    other_token = TOKEN.search(other.get("/login").text)
    assert other_token
    assert plain.post("/logout", data={"csrf_token": other_token.group(1)}).status_code == 403

    # Every POST form on a selection of pages includes the hidden token.
    login(client, "pat@example.com")
    for path in ("/", "/book", "/appointments", "/notices"):
        html = client.get(path).text
        assert html.count('method="post"') >= 1
        assert html.count('method="post"') == html.count('name="csrf_token"'), path


def test_account_lockout_after_repeated_failures(db: Session) -> None:
    """Five wrong passwords lock the account for 15 minutes, even against the right password."""
    actor = make_patient(db)
    start = utcnow()
    for _ in range(MAX_FAILED_LOGINS):
        assert authenticate(db, "pat@example.com", "wrong-password-1", now=start) is None
        db.commit()
    user = db.scalar(select(UserAccount).where(UserAccount.id == actor.user_id))
    assert user and user.locked_until and user.locked_until > start
    assert authenticate(db, "pat@example.com", PASSWORD, now=start + timedelta(minutes=5)) is None
    assert authenticate(db, "pat@example.com", PASSWORD, now=start + timedelta(minutes=16))
    db.refresh(user)
    assert user.failed_login_count == 0 and user.locked_until is None
    actions = set(db.scalars(select(AuditEvent.action)))
    assert {"auth.locked", "auth.login_failed", "auth.login"} <= actions

    # Unknown accounts fail the same way without errors.
    assert authenticate(db, "nobody@example.com", PASSWORD) is None


def test_rate_limiter_and_login_throttling(client: CsrfClient, db: Session) -> None:
    """The limiter slides, and repeated login attempts from one address get 429."""
    limiter = RateLimiter()
    for second in range(3):
        limiter.check("k", 3, 60, now=100 + second)
    with pytest.raises(RateLimited) as blocked:
        limiter.check("k", 3, 60, now=103)
    assert 50 < blocked.value.retry_after <= 60
    limiter.check("k", 3, 60, now=161)  # the oldest events left the window
    limiter.check("other", 3, 60, now=103)  # keys are independent

    make_patient(db)
    statuses = [
        client.post("/login", data={"email": f"x{i}@example.com", "password": "nope-nope-1"})
        for i in range(21)
    ]
    assert [r.status_code for r in statuses[:20]] == [400] * 20
    assert statuses[20].status_code == 429 and "Retry-After" in statuses[20].headers


def test_security_headers_and_hidden_api_docs(client: CsrfClient) -> None:
    """Pages carry hardening headers and are not cacheable; API docs are off outside dev."""
    page = client.get("/login")
    headers = page.headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in headers["content-security-policy"]
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert headers["cache-control"] == "no-store"
    assert "javascript:" not in page.text and "style=" not in page.text
    static = client.get("/static/app.css")
    assert static.status_code == 200 and static.headers["x-content-type-options"] == "nosniff"
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_session_expiry_rotation_and_logout(client: CsrfClient, db: Session) -> None:
    """Sessions expire when idle or too old, are replaced at login, and end at logout."""
    patient = make_patient(db)
    staff = make_staff(db)
    user = db.get(UserAccount, patient.user_id)
    staff_user = db.get(UserAccount, staff.user_id)
    assert user and staff_user
    now = utcnow()

    token = create_session(db, user, now=now)
    assert resolve_session(db, token, now=now + timedelta(hours=7)) is not None  # touches it
    assert resolve_session(db, token, now=now + timedelta(hours=16)) is None  # idle 9h > 8h
    assert db.scalar(select(UserSession.id)) is None  # expired sessions are removed

    staff_token = create_session(db, staff_user, now=now)
    assert resolve_session(db, staff_token, now=now + timedelta(minutes=29)) is not None
    assert resolve_session(db, staff_token, now=now + timedelta(minutes=29 + 31)) is None

    daily = create_session(db, user, now=now)
    for hours in (6, 12, 18, 23):  # kept alive by activity, but never beyond 24 hours
        assert resolve_session(db, daily, now=now + timedelta(hours=hours)) is not None
    assert resolve_session(db, daily, now=now + timedelta(hours=25)) is None
    assert resolve_session(db, None) is None and resolve_session(db, "garbage") is None
    db.commit()

    login(client, "pat@example.com")
    first = client.cookies[COOKIE_NAME]
    login(client, "pat@example.com")  # logging in again must not reuse the session id
    second = client.cookies[COOKIE_NAME]
    assert first != second
    stale = new_client()
    stale.cookies.set(COOKIE_NAME, first)
    assert stale.get("/appointments").status_code == 303  # the old session is dead
    assert client.get("/appointments").status_code == 200
    client.post("/logout")
    assert client.get("/appointments").status_code == 303


def test_hostile_text_is_escaped_everywhere(client: CsrfClient, db: Session) -> None:
    """Script and markup typed by users is shown as text on patient and staff pages."""
    make_staff(db)
    attack = '"><script>alert(1)</script><img src=x onerror=alert(2)>'
    client.post(
        "/register",
        data={
            "email": "evil@example.com",
            "password": PASSWORD,
            "full_name": attack,
            "date_of_birth": "1990-01-01",
            "phone": "+91 90000 00000",
        },
    )
    client.post("/book", data={"concern": attack + " lasting two weeks", "notice_ack": "1"})
    intake_path = client.get("/book", follow_redirects=False)  # form page itself
    assert intake_path.status_code == 200
    client.post("/book", data={"concern": "I need help right now " + attack, "notice_ack": "1"})

    pages = [client.get("/"), client.get("/appointments"), client.get("/notices")]
    staff = new_client()
    login(staff, "desk@example.com")
    for path in ("/staff", "/staff/patients?q=script", "/staff/handoffs?status=all"):
        pages.append(staff.get(path))
    for page in pages:
        assert page.status_code == 200
        assert "<script>alert" not in page.text and "<img src=x" not in page.text
    patients = staff.get("/staff/patients?q=alert")
    assert "&lt;script&gt;" in patients.text


def test_error_pages_do_not_leak_details(db: Session) -> None:
    """An unexpected error shows a generic page with a reference; busy DB shows a retry page."""
    app: FastAPI = create_app()

    @app.get("/boom")
    def boom() -> None:
        """Raise an unexpected error.

        Raises:
            RuntimeError: Always, with a secret-looking message.
        """
        raise RuntimeError("secret internal detail")

    @app.get("/busy")
    def busy() -> None:
        """Raise a database error as if the database were unavailable.

        Raises:
            OperationalError: Always.
        """
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    client = TestClient(app, raise_server_exceptions=False)
    crash = client.get("/boom")
    assert crash.status_code == 500
    assert "secret internal detail" not in crash.text and "Traceback" not in crash.text
    assert re.search(r"Reference: [0-9a-f]{32}", crash.text)
    assert crash.headers["x-content-type-options"] == "nosniff"
    unavailable = client.get("/busy")
    assert unavailable.status_code == 503 and "try again" in unavailable.text
    assert "connection refused" not in unavailable.text


def test_production_settings_guard() -> None:
    """Production refuses to start with the development secret or a short one."""
    validate_for_environment(Settings(environment="dev"))
    for secret in ("dev-only-insecure-secret", "too-short"):
        with pytest.raises(RuntimeError):
            validate_for_environment(Settings(environment="prod", session_secret=secret))
    validate_for_environment(Settings(environment="prod", session_secret="x" * 40))


class _Orig(Exception):
    """A stand-in for a PostgreSQL error carrying a SQLSTATE code."""

    def __init__(self, sqlstate: str) -> None:
        """Create the error.

        Args:
            sqlstate: The SQLSTATE code, for example ``40P01`` for a deadlock.
        """
        super().__init__(sqlstate)
        self.sqlstate = sqlstate


def test_transaction_retry_on_deadlock(db: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deadlocks are retried; other errors and persistent conflicts are not hidden."""
    monkeypatch.setattr("time.sleep", lambda _: None)

    class Service:
        """A service whose method fails a configurable number of times."""

        def __init__(self, failures: int, sqlstate: str) -> None:
            """Create the service.

            Args:
                failures: How many calls fail before one succeeds.
                sqlstate: The SQLSTATE of the failures.
            """
            self.failures, self.sqlstate, self.calls = failures, sqlstate, 0

        @retry_transaction()
        def work(self, db: Session) -> str:
            """Fail with a database error until the failure budget is used up.

            Args:
                db: The session (unused).

            Returns:
                ``done`` on success.

            Raises:
                OperationalError: While failures remain.
            """
            self.calls += 1
            if self.calls <= self.failures:
                raise OperationalError("UPDATE", {}, _Orig(self.sqlstate))
            return "done"

    recovering = Service(failures=2, sqlstate="40P01")
    assert recovering.work(db) == "done" and recovering.calls == 3
    exhausted = Service(failures=5, sqlstate="40001")
    with pytest.raises(OperationalError):
        exhausted.work(db)
    assert exhausted.calls == 3
    other = Service(failures=1, sqlstate="23505")
    with pytest.raises(OperationalError):
        other.work(db)
    assert other.calls == 1

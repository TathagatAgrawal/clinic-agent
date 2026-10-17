"""Registration, login and logout routes."""

from __future__ import annotations

import ipaddress
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.deps import OptionalActor
from clinic_agent.auth.service import RegistrationError, authenticate, register_patient
from clinic_agent.auth.sessions import (
    ABSOLUTE_LIFETIME,
    COOKIE_NAME,
    create_session,
    delete_session,
)
from clinic_agent.config import get_settings
from clinic_agent.db.models import UserAccount
from clinic_agent.db.session import SessionDep
from clinic_agent.web.ratelimit import limiter
from clinic_agent.web.templating import render

router = APIRouter()


def safe_next(target: str | None) -> str | None:
    """Accept only same-site relative redirect targets.

    Args:
        target: The ``next`` form or query value.

    Returns:
        The target if it is a relative path starting with a single slash, otherwise None.
    """
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return None


def client_ip(request: Request) -> str | None:
    """Return the client IP if it parses as an address.

    Args:
        request: The current request.

    Returns:
        The textual IP address, or None if unknown or not a valid address (for example in tests).
    """
    host = request.client.host if request.client else None
    try:
        return str(ipaddress.ip_address(host)) if host else None
    except ValueError:
        return None


def home_for(user: UserAccount) -> str:
    """Return the landing path for a role.

    Args:
        user: The signed-in account.

    Returns:
        ``/staff`` for staff and admins, ``/`` for patients.
    """
    return "/staff" if user.role in ("staff", "admin") else "/"


def start_session_response(
    request: Request, db: SessionDep, user: UserAccount, destination: str
) -> RedirectResponse:
    """Create a session and return a redirect that sets the session cookie.

    Args:
        request: The current request (for client IP and user agent).
        db: Request-scoped database session.
        user: The authenticated account.
        destination: Path to redirect to.

    Returns:
        A 303 redirect with the HttpOnly session cookie set.
    """
    delete_session(db, request.cookies.get(COOKIE_NAME))  # rotate: never reuse a session id
    token = create_session(
        db,
        user,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    response = RedirectResponse(destination, status_code=303)
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=int(ABSOLUTE_LIFETIME.total_seconds()),
        httponly=True,
        samesite="lax",
        secure=get_settings().environment == "prod",
    )
    return response


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request, actor: OptionalActor, next: str | None = None) -> Response:
    """Show the login form, or redirect if already signed in.

    Args:
        request: The current request.
        actor: The signed-in user, if any.
        next: Optional path to return to after login.

    Returns:
        The login page, or a redirect to the home page.
    """
    if actor is not None:
        return RedirectResponse("/", status_code=303)
    return render(request, "login.html", next=safe_next(next), error=None)


@router.post("/login")
def login_submit(
    request: Request,
    db: SessionDep,
    email: Annotated[str, Form()],
    password: Annotated[str, Form()],
    next: Annotated[str | None, Form()] = None,
) -> Response:
    """Authenticate and start a session.

    Args:
        request: The current request.
        db: Request-scoped database session.
        email: Submitted email.
        password: Submitted password.
        next: Optional path to return to after login.

    Returns:
        A redirect with the session cookie on success, or the login page with an error (400).
    """
    limiter.check(f"login-ip:{client_ip(request) or 'unknown'}", 20, 600)
    limiter.check(f"login-email:{email.strip().lower()}", 10, 900)
    user = authenticate(db, email, password)
    if user is None:
        return render(
            request,
            "login.html",
            status_code=400,
            next=safe_next(next),
            error="Incorrect email or password.",
        )
    return start_session_response(request, db, user, safe_next(next) or home_for(user))


@router.get("/register", response_class=HTMLResponse)
def register_form(request: Request, actor: OptionalActor) -> Response:
    """Show the patient registration form.

    Args:
        request: The current request.
        actor: The signed-in user, if any.

    Returns:
        The registration page, or a redirect to the home page if already signed in.
    """
    if actor is not None:
        return RedirectResponse("/", status_code=303)
    return render(request, "register.html", error=None, form={})


@router.post("/register")
def register_submit(
    request: Request,
    db: SessionDep,
    email: Annotated[str, Form()],
    password: Annotated[str, Form()],
    full_name: Annotated[str, Form()],
    date_of_birth: Annotated[date, Form()],
    phone: Annotated[str, Form()],
) -> Response:
    """Register a patient and sign them in.

    Args:
        request: The current request.
        db: Request-scoped database session.
        email: Login email.
        password: Chosen password.
        full_name: Patient's full name.
        date_of_birth: Patient's date of birth.
        phone: Contact phone number.

    Returns:
        A redirect to the home page with the session cookie, or the form with an error (400).
    """
    limiter.check(f"register-ip:{client_ip(request) or 'unknown'}", 10, 3600)
    try:
        user, _ = register_patient(
            db,
            email=email,
            password=password,
            full_name=full_name,
            date_of_birth=date_of_birth,
            phone=phone,
        )
    except RegistrationError as error:
        form = {
            "email": email,
            "full_name": full_name,
            "phone": phone,
            "date_of_birth": date_of_birth,
        }
        return render(request, "register.html", status_code=400, error=str(error), form=form)
    return start_session_response(request, db, user, "/")


@router.post("/logout")
def logout(request: Request, db: SessionDep, actor: OptionalActor) -> Response:
    """End the current session.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in user, if any.

    Returns:
        A redirect to the login page with the session cookie cleared.
    """
    delete_session(db, request.cookies.get(COOKIE_NAME))
    if actor is not None:
        AuditService.record(db, actor, actions.AUTH_LOGOUT, "user_account", actor.user_id)
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE_NAME)
    return response

"""Jinja2 environment and the ``render`` helper shared by all routes."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from clinic_agent.clock import clinic_tz
from clinic_agent.config import get_clinic_config, get_copy
from clinic_agent.directory.service import doctor_labels, language_names
from clinic_agent.web.csrf import inject_csrf

WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=WEB_DIR / "templates")

STATUS_LABELS = {
    "confirmed": "Confirmed",
    "cancelled": "Cancelled",
    "completed": "Completed",
    "no_show": "No-show",
    "rescheduled": "Rescheduled",
}


def localdt(value: datetime | None) -> str:
    """Format an instant as clinic-local date and time with the zone abbreviation.

    Args:
        value: A timezone-aware instant, or None.

    Returns:
        For example ``Wed 21 Oct 2026, 09:00 IST``, or an empty string for None.
    """
    return value.astimezone(clinic_tz()).strftime("%a %d %b %Y, %H:%M %Z") if value else ""


def localtime(value: datetime | None) -> str:
    """Format an instant as clinic-local time of day.

    Args:
        value: A timezone-aware instant, or None.

    Returns:
        For example ``09:00``, or an empty string for None.
    """
    return value.astimezone(clinic_tz()).strftime("%H:%M") if value else ""


def localday(value: datetime | Any) -> str:
    """Format an instant or date as a clinic-local calendar day.

    Args:
        value: A timezone-aware datetime or a plain date.

    Returns:
        For example ``Wed 21 Oct 2026``.
    """
    if isinstance(value, datetime):
        value = value.astimezone(clinic_tz())
    return value.strftime("%a %d %b %Y")


def status_label(status: str) -> str:
    """Return the display label of an appointment status.

    Args:
        status: The stored status value.

    Returns:
        A human-readable label.
    """
    return STATUS_LABELS.get(status, status)


templates.env.filters.update(
    localdt=localdt,
    localtime=localtime,
    localday=localday,
    status_label=status_label,
    language_names=language_names,
)


def _doctor_label_function(request: Request) -> Callable[[Any], str]:
    """Build the ``doctor_label`` template function for a request.

    The labels (name, title and specialties of every doctor) are loaded once, on first use, with
    the request's own database session, so templates can label doctors without each route
    having to pass them in.

    Args:
        request: The current request; ``request.state.db`` is set by the actor dependency.

    Returns:
        A function from a doctor to its picker label.
    """
    cache: dict[Any, str] = {}

    def label(doctor: Any) -> str:
        """Return the picker label of a doctor.

        Args:
            doctor: A doctor row.

        Returns:
            The label, or the plain name if labels are unavailable.
        """
        db = getattr(request.state, "db", None)
        if not cache and db is not None:
            cache.update(doctor_labels(db))
        return str(cache.get(doctor.id) or doctor.display_name)

    return label


def render(
    request: Request, template: str, *, status_code: int = 200, **context: Any
) -> HTMLResponse:
    """Render a template with the standard context (actor and clinic name).

    Args:
        request: The current request; ``request.state.actor`` is exposed to templates.
        template: Template file name under ``web/templates``.
        status_code: HTTP status for the response.
        **context: Additional template variables.

    Returns:
        The rendered HTML response.
    """
    base = {
        "actor": getattr(request.state, "actor", None),
        "clinic_name": get_clinic_config().clinic.name,
        "unread_notices": getattr(request.state, "unread_notices", 0),
        "no_reminders_note": get_copy().messages["no_reminders_note"],
        "emergency_number": get_clinic_config().clinic.emergency_number,
        "request_id": getattr(request.state, "request_id", None),
        "doctor_label": _doctor_label_function(request),
        "clinic": get_clinic_config().clinic,
    }
    html = templates.get_template(template).render({**base, **context, "request": request})
    cookie_value = getattr(request.state, "csrf_cookie", None)
    if cookie_value:
        html = inject_csrf(html, cookie_value)
    return HTMLResponse(html, status_code=status_code)

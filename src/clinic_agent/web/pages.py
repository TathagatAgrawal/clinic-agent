"""Role-gated landing pages. Later phases replace the placeholders with real dashboards."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.auth.deps import AnyActor
from clinic_agent.db.session import SessionDep
from clinic_agent.portal import service as portal_service
from clinic_agent.web.templating import render

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def home(request: Request, db: SessionDep, actor: AnyActor) -> Response:
    """Show the signed-in user's landing page, sending staff to their dashboard.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in user.

    Returns:
        The patient home page, or a redirect to ``/staff`` for staff and admins.
    """
    if actor.is_staff:
        return RedirectResponse("/staff", status_code=303)
    upcoming = portal_service.list_appointments(db, actor).upcoming
    return render(request, "home.html", next_appointment=upcoming[0] if upcoming else None)

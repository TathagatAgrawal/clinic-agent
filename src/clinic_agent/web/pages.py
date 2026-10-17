"""Role-gated landing pages. Later phases replace the placeholders with real dashboards."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.auth.deps import AnyActor, StaffActor
from clinic_agent.web.templating import render

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def home(request: Request, actor: AnyActor) -> Response:
    """Show the signed-in user's landing page, sending staff to their dashboard.

    Args:
        request: The current request.
        actor: The signed-in user.

    Returns:
        The patient home page, or a redirect to ``/staff`` for staff and admins.
    """
    if actor.is_staff:
        return RedirectResponse("/staff", status_code=303)
    return render(request, "home.html")


@router.get("/staff", response_class=HTMLResponse)
def staff_home(request: Request, actor: StaffActor) -> Response:
    """Show the staff dashboard (placeholder until Phase 3).

    Args:
        request: The current request.
        actor: The signed-in staff or admin user.

    Returns:
        The staff home page.
    """
    return render(request, "staff_home.html")

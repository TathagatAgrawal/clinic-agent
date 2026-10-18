"""The "Our doctors" page, visible to any signed-in user."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response

from clinic_agent.auth.deps import AnyActor
from clinic_agent.db.session import SessionDep
from clinic_agent.directory import service
from clinic_agent.web.templating import render

router = APIRouter()


@router.get("/doctors", response_class=HTMLResponse)
def doctors(request: Request, db: SessionDep, actor: AnyActor) -> Response:
    """Show every active doctor with specialties, experience, languages and biography.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in user.

    Returns:
        The doctors page.
    """
    return render(request, "doctors.html", cards=service.active_cards(db))

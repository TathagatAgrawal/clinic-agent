"""Staff routes for the handoff queue."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.auth.deps import StaffActor
from clinic_agent.db.session import SessionDep
from clinic_agent.handoff import service
from clinic_agent.web.templating import render

router = APIRouter(prefix="/staff/handoffs")


@router.get("", response_class=HTMLResponse)
def queue(request: Request, db: SessionDep, actor: StaffActor, status: str = "open") -> Response:
    """Show the handoff queue.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        status: ``open`` (default), ``resolved`` or ``all``.

    Returns:
        The queue page.
    """
    return render(
        request,
        "staff_handoffs.html",
        items=service.list_handoffs(db, actor, status),
        status=status,
        reasons=service.REASON_LABELS,
    )


@router.get("/{handoff_id}", response_class=HTMLResponse)
def detail(
    request: Request,
    db: SessionDep,
    actor: StaffActor,
    handoff_id: uuid.UUID,
    wording: str | None = None,
) -> Response:
    """Show one request; the patient's original wording is shown only on explicit request.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        handoff_id: The request id.
        wording: ``1`` to reveal the patient's original wording (audited).

    Returns:
        The request page.
    """
    view = service.get_handoff(db, actor, handoff_id, show_wording=wording == "1")
    return render(
        request,
        "staff_handoff.html",
        view=view,
        reasons=service.REASON_LABELS,
        show_wording=wording == "1",
    )


@router.post("/{handoff_id}")
def update(
    db: SessionDep,
    actor: StaffActor,
    handoff_id: uuid.UUID,
    action: Annotated[str, Form()],
    note: Annotated[str, Form()] = "",
) -> Response:
    """Assign, start, resolve or reopen a request.

    Args:
        db: Request-scoped database session.
        actor: The signed-in staff user.
        handoff_id: The request id.
        action: ``assign_me``, ``start``, ``resolve`` or ``reopen``.
        note: Resolution note.

    Returns:
        A redirect back to the request page.
    """
    service.update_handoff(db, actor, handoff_id, action, note)
    return RedirectResponse(f"/staff/handoffs/{handoff_id}", status_code=303)

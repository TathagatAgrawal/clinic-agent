"""Liveness and database health endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from clinic_agent.db.session import SessionDep

router = APIRouter()


@router.get("/healthz")
def healthz(session: SessionDep) -> JSONResponse:
    """Report whether the application and its database are reachable.

    Args:
        session: Request-scoped database session.

    Returns:
        A 200 response with ``{"status": "ok"}`` or a 503 response if the database check fails.
    """
    try:
        session.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse({"status": "unavailable", "db": "error"}, status_code=503)
    return JSONResponse({"status": "ok", "db": "ok"})

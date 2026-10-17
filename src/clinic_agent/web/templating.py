"""Jinja2 environment and the ``render`` helper shared by all routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from clinic_agent.config import get_clinic_config

WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=WEB_DIR / "templates")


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
    }
    return templates.TemplateResponse(
        request, template, {**base, **context}, status_code=status_code
    )

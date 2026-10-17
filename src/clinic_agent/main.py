"""FastAPI application factory."""

from __future__ import annotations

import structlog
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from clinic_agent import __version__
from clinic_agent.auth import routes as auth_routes
from clinic_agent.config import get_settings
from clinic_agent.handoff import routes as handoff_routes
from clinic_agent.intake import routes as intake_routes
from clinic_agent.logging_config import configure_logging
from clinic_agent.portal import routes as portal_routes
from clinic_agent.staff import routes as staff_routes
from clinic_agent.web import health, pages
from clinic_agent.web.errors import register_error_handlers
from clinic_agent.web.middleware import request_context_middleware
from clinic_agent.web.templating import WEB_DIR

log = structlog.get_logger(__name__)


def create_app() -> FastAPI:
    """Build the application: logging, middleware and routers.

    Returns:
        A configured :class:`fastapi.FastAPI` instance. Run with
        ``uvicorn clinic_agent.main:create_app --factory``.
    """
    settings = get_settings()
    configure_logging(settings.environment, settings.log_level)
    app = FastAPI(title="AI Clinic Scheduler", version=__version__)
    app.middleware("http")(request_context_middleware)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth_routes.router)
    app.include_router(pages.router)
    app.include_router(portal_routes.router)
    app.include_router(intake_routes.router)
    app.include_router(handoff_routes.router)
    app.include_router(staff_routes.router)
    log.info(
        "app.started",
        environment=settings.environment,
        llm_available=settings.llm_available,
        clinic_timezone=settings.clinic_timezone,
    )
    return app

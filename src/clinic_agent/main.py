"""FastAPI application factory."""

from __future__ import annotations

import structlog
from fastapi import FastAPI

from clinic_agent import __version__
from clinic_agent.config import get_settings
from clinic_agent.logging_config import configure_logging
from clinic_agent.web import health
from clinic_agent.web.middleware import request_context_middleware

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
    app.include_router(health.router)
    log.info(
        "app.started",
        environment=settings.environment,
        llm_available=settings.llm_available,
        clinic_timezone=settings.clinic_timezone,
    )
    return app

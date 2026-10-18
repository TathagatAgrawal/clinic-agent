"""FastAPI application factory."""

from __future__ import annotations

import structlog
from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles

from clinic_agent import __version__
from clinic_agent.admin import routes as admin_routes
from clinic_agent.auth import routes as auth_routes
from clinic_agent.config import get_settings, validate_for_environment
from clinic_agent.directory import routes as directory_routes
from clinic_agent.handoff import routes as handoff_routes
from clinic_agent.intake import routes as intake_routes
from clinic_agent.logging_config import configure_logging
from clinic_agent.portal import routes as portal_routes
from clinic_agent.staff import routes as staff_routes
from clinic_agent.web import health, pages
from clinic_agent.web.csrf import csrf_cookie_middleware, verify_csrf
from clinic_agent.web.errors import register_error_handlers
from clinic_agent.web.middleware import request_context_middleware, security_headers_middleware
from clinic_agent.web.templating import WEB_DIR

log = structlog.get_logger(__name__)

# Every route module the application serves. Tests walk this list to check access rules.
ROUTERS = [
    health.router,
    auth_routes.router,
    pages.router,
    portal_routes.router,
    intake_routes.router,
    handoff_routes.router,
    staff_routes.router,
    admin_routes.router,
    directory_routes.router,
]


def create_app() -> FastAPI:
    """Build the application: logging, middleware and routers.

    Returns:
        A configured :class:`fastapi.FastAPI` instance. Run with
        ``uvicorn clinic_agent.main:create_app --factory``.
    """
    settings = get_settings()
    validate_for_environment(settings)
    configure_logging(settings.environment, settings.log_level)
    development = settings.environment == "dev"
    app = FastAPI(
        title="AI Clinic Scheduler",
        version=__version__,
        dependencies=[Depends(verify_csrf)],
        docs_url="/docs" if development else None,
        redoc_url=None,
        openapi_url="/openapi.json" if development else None,
    )
    # Middleware added later wraps earlier ones: security headers outermost, then the CSRF cookie,
    # then the request id.
    app.middleware("http")(request_context_middleware)
    app.middleware("http")(csrf_cookie_middleware)
    app.middleware("http")(security_headers_middleware)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    register_error_handlers(app)
    for router in ROUTERS:
        app.include_router(router)
    log.info(
        "app.started",
        environment=settings.environment,
        llm_available=settings.llm_available,
        clinic_timezone=settings.clinic_timezone,
    )
    return app

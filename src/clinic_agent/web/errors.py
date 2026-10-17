"""Exception handlers that turn domain and HTTP errors into HTML responses."""

from __future__ import annotations

from urllib.parse import quote

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException as StarletteHTTPException

from clinic_agent.auth.deps import Forbidden, LoginRequired
from clinic_agent.booking.errors import BookingError, NotAuthorized, NotFound, PolicyViolation
from clinic_agent.web.csrf import CsrfFailed
from clinic_agent.web.middleware import apply_security_headers
from clinic_agent.web.ratelimit import RateLimited
from clinic_agent.web.templating import render

log = structlog.get_logger(__name__)
ERROR_TITLES = {
    403: "Not allowed",
    404: "Page not found",
    405: "Method not allowed",
}


def register_error_handlers(app: FastAPI) -> None:
    """Attach the application's exception handlers.

    Args:
        app: The FastAPI application.
    """

    @app.exception_handler(LoginRequired)
    async def login_required_handler(request: Request, exc: LoginRequired) -> Response:
        """Redirect unauthenticated users to the login page, remembering where they were going.

        Args:
            request: The failed request.
            exc: The raised exception (unused).

        Returns:
            A redirect to ``/login``.
        """
        target = request.url.path
        if request.method == "GET":
            return RedirectResponse(f"/login?next={quote(target)}", status_code=303)
        return RedirectResponse("/login", status_code=303)

    @app.exception_handler(Forbidden)
    async def forbidden_handler(request: Request, exc: Forbidden) -> Response:
        """Render the 403 page.

        Args:
            request: The failed request.
            exc: The raised exception (unused).

        Returns:
            A 403 HTML response.
        """
        return render(request, "error.html", status_code=403, title=ERROR_TITLES[403], message=None)

    @app.exception_handler(BookingError)
    async def booking_error_handler(request: Request, exc: BookingError) -> Response:
        """Render booking errors with their user-facing message.

        Args:
            request: The failed request.
            exc: The booking error.

        Returns:
            An HTML error page: 404 for missing entities, 403 for forbidden actions, 400 for
            policy violations and 409 for conflicts such as an unavailable slot.
        """
        if isinstance(exc, NotFound):
            status = 404
        elif isinstance(exc, NotAuthorized):
            status = 403
        elif isinstance(exc, PolicyViolation):
            status = 400
        else:
            status = 409
        return render(
            request,
            "error.html",
            status_code=status,
            title="That did not work",
            message=str(exc),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
        """Render HTTP errors (404 and others) as an HTML error page.

        Args:
            request: The failed request.
            exc: The raised HTTP exception.

        Returns:
            An HTML error response with the exception's status code.
        """
        title = ERROR_TITLES.get(exc.status_code, "Something went wrong")
        return render(request, "error.html", status_code=exc.status_code, title=title, message=None)

    @app.exception_handler(CsrfFailed)
    async def csrf_failed_handler(request: Request, exc: CsrfFailed) -> Response:
        """Explain a rejected form submission.

        Args:
            request: The failed request.
            exc: The raised exception (unused).

        Returns:
            A 403 page asking the user to reload and try again.
        """
        return render(
            request,
            "error.html",
            status_code=403,
            title="Please try again",
            message="Your session or the form has expired. Reload the page and try again.",
        )

    @app.exception_handler(RateLimited)
    async def rate_limited_handler(request: Request, exc: RateLimited) -> Response:
        """Tell the user to slow down.

        Args:
            request: The failed request.
            exc: The raised exception with the wait time.

        Returns:
            A 429 page with a ``Retry-After`` header.
        """
        response = render(
            request,
            "error.html",
            status_code=429,
            title="Too many attempts",
            message=f"Please wait about {max(1, exc.retry_after // 60)} minute(s) and try again.",
        )
        response.headers["Retry-After"] = str(exc.retry_after)
        return response

    @app.exception_handler(OperationalError)
    async def database_busy_handler(request: Request, exc: OperationalError) -> Response:
        """Handle database conflicts or outages that survived the automatic retries.

        Args:
            request: The failed request.
            exc: The raised exception (unused).

        Returns:
            A 503 page asking the user to retry.
        """
        log.error("db.operational_error", error=str(exc.orig)[:200])
        return render(
            request,
            "error.html",
            status_code=503,
            title="We are busy",
            message="The system could not complete that just now. Please try again in a moment.",
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> Response:
        """Show a generic error page with a reference the clinic can look up in the logs.

        Args:
            request: The failed request.
            exc: The unexpected exception (details are only in the logs).

        Returns:
            A 500 page that includes the request id.
        """
        return apply_security_headers(
            render(
                request,
                "error.html",
                status_code=500,
                title="Something went wrong",
                message="We could not complete that. Nothing was changed. Please try again.",
            )
        )

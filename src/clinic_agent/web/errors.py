"""Exception handlers that turn domain and HTTP errors into HTML responses."""

from __future__ import annotations

from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from clinic_agent.auth.deps import Forbidden, LoginRequired
from clinic_agent.booking.errors import BookingError, NotAuthorized, NotFound, PolicyViolation
from clinic_agent.web.templating import render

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

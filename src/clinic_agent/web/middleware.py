"""Request-context middleware: request id binding and per-request access logging."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import Request, Response

from clinic_agent.config import get_settings

log = structlog.get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


async def request_context_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind a request id to the logging context and log the completed request.

    An incoming ``X-Request-ID`` header is honoured (truncated to 64 characters); otherwise a new
    id is generated. The id is stored on ``request.state`` for use by the audit service and is
    returned in the response headers.

    Args:
        request: The incoming request.
        call_next: The next ASGI handler in the chain.

    Returns:
        The downstream response with the request id header set.
    """
    request_id = (request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex)[:64]
    request.state.request_id = request_id
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("http.unhandled_error", method=request.method, path=request.url.path)
        raise
    duration_ms = round((time.perf_counter() - started) * 1000, 1)
    log.info(
        "http.request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=duration_ms,
    )
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


def apply_security_headers(response: Response) -> Response:
    """Add the standard security headers to a response.

    Args:
        response: The response to modify.

    Returns:
        The same response. HTML pages are also marked ``no-store`` because they can contain health
        information, and HSTS is added in production.
    """
    headers = response.headers
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "same-origin"
    headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
    headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    if headers.get("content-type", "").startswith("text/html"):
        headers["Cache-Control"] = "no-store"
    if get_settings().environment == "prod":
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


async def security_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach security headers to every response.

    Args:
        request: The incoming request.
        call_next: The next ASGI handler.

    Returns:
        The downstream response with security headers applied.
    """
    return apply_security_headers(await call_next(request))

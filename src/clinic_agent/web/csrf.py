"""CSRF protection using an HMAC-bound double-submit cookie.

Every browser gets a random ``clinic_csrf`` cookie. Forms carry a token equal to
``HMAC(SESSION_SECRET, cookie value)``, which an attacker's site can neither read nor forge. Every
non-safe request must present that token in the ``csrf_token`` form field or the ``X-CSRF-Token``
header. This works before sign-in too, so login and registration are protected as well.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from clinic_agent.config import get_settings

CSRF_COOKIE = "clinic_csrf"
CSRF_FIELD = "csrf_token"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_POST_FORM = re.compile(r"(<form\b[^>]*\bmethod\s*=\s*[\"']post[\"'][^>]*>)", re.IGNORECASE)


class CsrfFailed(Exception):
    """The request did not carry a valid CSRF token."""


def expected_token(cookie_value: str) -> str:
    """Compute the token that belongs to a CSRF cookie value.

    Args:
        cookie_value: The browser's ``clinic_csrf`` cookie.

    Returns:
        The hex HMAC-SHA256 of the cookie value under the application secret.
    """
    secret = get_settings().session_secret.encode()
    return hmac.new(secret, cookie_value.encode(), hashlib.sha256).hexdigest()


def inject_csrf(html: str, cookie_value: str) -> str:
    """Add the hidden token field to every ``method="post"`` form in rendered HTML.

    Args:
        html: Rendered page HTML.
        cookie_value: The browser's CSRF cookie value.

    Returns:
        The HTML with a hidden ``csrf_token`` input right after each POST form's opening tag.
    """
    field = f'<input type="hidden" name="{CSRF_FIELD}" value="{expected_token(cookie_value)}">'
    return _POST_FORM.sub(lambda match: match.group(1) + field, html)


async def csrf_cookie_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Make sure the browser has a CSRF cookie and expose it on ``request.state``.

    Args:
        request: The incoming request.
        call_next: The next ASGI handler.

    Returns:
        The downstream response, with the cookie set if it was missing.
    """
    existing = request.cookies.get(CSRF_COOKIE)
    fresh = not existing or len(existing) < 20
    cookie_value = secrets.token_urlsafe(32) if fresh else str(existing)
    request.state.csrf_cookie = cookie_value
    request.state.csrf_cookie_is_new = fresh
    response = await call_next(request)
    if fresh:
        response.set_cookie(
            CSRF_COOKIE,
            cookie_value,
            httponly=True,
            samesite="lax",
            secure=get_settings().environment == "prod",
        )
    return response


async def verify_csrf(request: Request) -> None:
    """Reject non-safe requests that lack a valid token (applied to the whole application).

    Args:
        request: The incoming request.

    Raises:
        CsrfFailed: If the token is missing, wrong, or the browser had no CSRF cookie yet.
    """
    if request.method in SAFE_METHODS:
        return
    supplied = request.headers.get(CSRF_HEADER)
    if not supplied:
        form = await request.form()
        supplied = str(form.get(CSRF_FIELD, ""))
    cookie_value = getattr(request.state, "csrf_cookie", "")
    if getattr(request.state, "csrf_cookie_is_new", True) or not hmac.compare_digest(
        supplied, expected_token(cookie_value)
    ):
        raise CsrfFailed

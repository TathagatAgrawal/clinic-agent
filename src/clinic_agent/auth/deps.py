"""FastAPI dependencies for authentication and role-based access control."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import func, select

from clinic_agent.auth.actor import Actor
from clinic_agent.auth.sessions import COOKIE_NAME, resolve_session
from clinic_agent.db.models import Notification
from clinic_agent.db.session import SessionDep


class LoginRequired(Exception):
    """Raised when a route needs a signed-in user; handled by redirecting to the login page."""


class Forbidden(Exception):
    """Raised when the signed-in user's role may not access the route; handled as a 403 page."""


def get_optional_actor(request: Request, db: SessionDep) -> Actor | None:
    """Resolve the session cookie to an actor, if there is a valid session.

    The actor is also stored on ``request.state.actor`` for templates and error pages.

    Args:
        request: The incoming request.
        db: Request-scoped database session.

    Returns:
        The signed-in actor, or None.
    """
    actor = resolve_session(db, request.cookies.get(COOKIE_NAME))
    request.state.actor = actor
    request.state.unread_notices = 0
    request.state.db = db
    if actor is not None and actor.patient_id is not None:
        request.state.unread_notices = (
            db.scalar(
                select(func.count())
                .select_from(Notification)
                .where(
                    Notification.patient_id == actor.patient_id, Notification.status == "pending"
                )
            )
            or 0
        )
    return actor


OptionalActor = Annotated[Actor | None, Depends(get_optional_actor)]


def require_login(actor: OptionalActor) -> Actor:
    """Require any signed-in user.

    Args:
        actor: The resolved actor, if any.

    Returns:
        The signed-in actor.

    Raises:
        LoginRequired: If nobody is signed in.
    """
    if actor is None:
        raise LoginRequired
    return actor


def _require_roles(*roles: str) -> Callable[[Actor], Actor]:
    """Build a dependency that allows only the given roles.

    Args:
        *roles: Allowed role names.

    Returns:
        A FastAPI dependency returning the actor or raising :class:`Forbidden`.
    """

    def dependency(actor: Annotated[Actor, Depends(require_login)]) -> Actor:
        """Check the actor's role.

        Args:
            actor: The signed-in actor.

        Returns:
            The actor, if its role is allowed.

        Raises:
            Forbidden: If the role is not allowed.
        """
        if actor.role not in roles:
            raise Forbidden
        return actor

    return dependency


require_patient = _require_roles("patient")
require_staff = _require_roles("staff", "admin")
require_admin = _require_roles("admin")

AnyActor = Annotated[Actor, Depends(require_login)]
PatientActor = Annotated[Actor, Depends(require_patient)]
StaffActor = Annotated[Actor, Depends(require_staff)]
AdminActor = Annotated[Actor, Depends(require_admin)]

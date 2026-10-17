"""Audit service: writes append-only events in the caller's transaction."""

from __future__ import annotations

import uuid
from typing import Any

import structlog
from sqlalchemy.orm import Session

from clinic_agent.auth.actor import Actor
from clinic_agent.db.models import AuditEvent


class AuditService:
    """Records audit events in the caller's session, so they commit or roll back with the change."""

    @staticmethod
    def record(
        db: Session,
        actor: Actor,
        action: str,
        entity_type: str,
        entity_id: uuid.UUID | None = None,
        *,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Add an audit event to the current transaction.

        The request id is taken from the structlog context bound by the request middleware.
        Metadata must contain only ids, codes and counts, never symptoms or other free text.

        Args:
            db: Database session of the surrounding transaction.
            actor: Who performed the action.
            action: One of the names in :mod:`clinic_agent.audit.actions`.
            entity_type: Type of the affected entity, for example ``"appointment"``.
            entity_id: Id of the affected entity, if any.
            reason: Optional reason, required by callers for manual overrides.
            metadata: Optional structured details (ids, codes, counts).

        Returns:
            The pending :class:`AuditEvent`.
        """
        request_id = structlog.contextvars.get_contextvars().get("request_id", "-")
        event = AuditEvent(
            actor_user_id=actor.user_id,
            actor_role=actor.role,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            reason=reason,
            request_id=str(request_id),
            event_metadata=metadata or {},
        )
        db.add(event)
        db.flush()
        return event

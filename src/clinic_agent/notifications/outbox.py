"""Transactional outbox: notification rows written in the same transaction as the change."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from clinic_agent.db.models import Notification


def enqueue(
    db: Session,
    *,
    patient_id: uuid.UUID,
    kind: str,
    appointment_id: uuid.UUID | None,
    payload: dict[str, Any],
) -> Notification:
    """Add a pending in-app notification to the current transaction.

    A later delivery worker can poll ``status = 'pending'`` rows; in v1 the patient's notice page
    is the only consumer.

    Args:
        db: Database session of the surrounding transaction.
        patient_id: The patient to notify.
        kind: One of ``booked``, ``cancelled``, ``rescheduled`` or ``status_changed``.
        appointment_id: The related appointment, if any.
        payload: Display data (doctor name, times); must not contain symptom text.

    Returns:
        The pending :class:`Notification`.
    """
    notification = Notification(
        patient_id=patient_id, appointment_id=appointment_id, kind=kind, payload=payload
    )
    db.add(notification)
    db.flush()
    return notification

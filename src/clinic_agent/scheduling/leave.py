"""Leave and blocked-time management for doctors."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import NotFound
from clinic_agent.db.models import Appointment, AvailabilityException, Doctor


def add_leave(
    db: Session,
    actor: Actor,
    *,
    doctor_id: uuid.UUID,
    start_at: datetime,
    end_at: datetime,
    kind: str = "leave",
    note: str | None = None,
) -> list[Appointment]:
    """Block a doctor's time and report the confirmed appointments it conflicts with.

    The doctor row is locked so the change serializes against concurrent bookings. Existing
    appointments are never cancelled automatically; the caller must handle the returned conflicts.

    Args:
        db: Database session.
        actor: Who is adding the leave.
        doctor_id: The doctor.
        start_at: Start of the blocked period (UTC).
        end_at: End of the blocked period (UTC).
        kind: ``leave`` or ``blocked``.
        note: Optional note.

    Returns:
        Confirmed appointments overlapping the blocked period, ordered by start.

    Raises:
        NotFound: If the doctor does not exist.
    """
    doctor = db.scalar(select(Doctor).where(Doctor.id == doctor_id).with_for_update())
    if doctor is None:
        raise NotFound("Doctor not found.")
    exception = AvailabilityException(
        doctor_id=doctor_id,
        start_at=start_at,
        end_at=end_at,
        kind=kind,
        note=note,
        created_by=actor.user_id,
    )
    db.add(exception)
    db.flush()
    AuditService.record(
        db,
        actor,
        actions.ADMIN_LEAVE_ADDED,
        "availability_exception",
        exception.id,
        metadata={"doctor_id": str(doctor_id), "kind": kind},
    )
    return list(
        db.scalars(
            select(Appointment)
            .where(
                Appointment.doctor_id == doctor_id,
                Appointment.status == "confirmed",
                Appointment.start_at < end_at,
                Appointment.blocked_until > start_at,
            )
            .order_by(Appointment.start_at)
        )
    )

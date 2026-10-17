"""A patient's own calendar: visits that would clash with a proposed slot.

A patient cannot be in two places at once. The database enforces this with an exclusion constraint
on ``tstzrange(start_at, end_at, '[)')`` per patient; this module applies the same definition (the
visit interval, without the doctor's buffer) earlier, so clashing times are never offered at all.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.db.models import Appointment
from clinic_agent.scheduling.slots import Interval, merge_intervals


def patient_visit_intervals(
    db: Session,
    patient_id: uuid.UUID,
    window_start: datetime,
    window_end: datetime,
    exclude_appointment_ids: set[uuid.UUID] | None = None,
) -> list[Interval]:
    """Load the patient's confirmed visit intervals that overlap a window.

    Args:
        db: Database session.
        patient_id: The patient.
        window_start: Start of the window.
        window_end: End of the window (exclusive).
        exclude_appointment_ids: Appointments to ignore, for example the one being rescheduled.

    Returns:
        Disjoint, sorted ``(start, end)`` intervals.
    """
    query = select(Appointment.start_at, Appointment.end_at).where(
        Appointment.patient_id == patient_id,
        Appointment.status == "confirmed",
        Appointment.start_at < window_end,
        Appointment.end_at > window_start,
    )
    if exclude_appointment_ids:
        query = query.where(Appointment.id.not_in(exclude_appointment_ids))
    return merge_intervals((start, end) for start, end in db.execute(query))


def overlaps(intervals: list[Interval], start: datetime, end: datetime) -> bool:
    """Check whether a half-open interval overlaps any of the given intervals.

    Args:
        intervals: Intervals to test against.
        start: Start of the proposed interval.
        end: End of the proposed interval (exclusive).

    Returns:
        True if any interval overlaps ``[start, end)``.
    """
    return any(busy_start < end and busy_end > start for busy_start, busy_end in intervals)


def patient_has_conflict(
    db: Session,
    patient_id: uuid.UUID,
    start: datetime,
    end: datetime,
    exclude_appointment_ids: set[uuid.UUID] | None = None,
) -> bool:
    """Check whether the patient already has a confirmed visit overlapping ``[start, end)``.

    Args:
        db: Database session.
        patient_id: The patient.
        start: Start of the proposed visit.
        end: End of the proposed visit.
        exclude_appointment_ids: Appointments to ignore.

    Returns:
        True if the proposed visit would clash with another of the patient's visits.
    """
    return overlaps(
        patient_visit_intervals(db, patient_id, start, end, exclude_appointment_ids), start, end
    )

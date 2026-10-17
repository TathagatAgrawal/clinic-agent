"""Slot generation: working hours minus leave minus existing bookings, in the clinic time zone."""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.clock import clinic_tz
from clinic_agent.config import SchedulingPolicy, get_clinic_config
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
)

Interval = tuple[datetime, datetime]


@dataclass(frozen=True)
class Slot:
    """A bookable slot.

    Attributes:
        doctor_id: The doctor offering the slot.
        start_at: Visit start (UTC).
        end_at: Visit end (UTC).
        blocked_until: End of the visit plus the type's buffer (UTC); the doctor is unavailable
            until then.
    """

    doctor_id: uuid.UUID
    start_at: datetime
    end_at: datetime
    blocked_until: datetime


def local_to_utc(day: date, wall_time: time, tz: ZoneInfo) -> datetime | None:
    """Convert a clinic-local wall-clock time to a UTC instant, handling daylight saving.

    A wall time that does not exist (spring-forward gap) yields None. An ambiguous wall time
    (fall-back repeat) resolves to its first occurrence.

    Args:
        day: The local calendar date.
        wall_time: The local wall-clock time.
        tz: The clinic time zone.

    Returns:
        The UTC instant, or None if the local time does not exist on that date.
    """
    local = datetime.combine(day, wall_time, tzinfo=tz)
    utc = local.astimezone(UTC)
    if utc.astimezone(tz).replace(tzinfo=None) != local.replace(tzinfo=None):
        return None
    return utc


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or touching intervals.

    Args:
        intervals: Intervals as ``(start, end)`` pairs.

    Returns:
        A sorted list of disjoint intervals.
    """
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def subtract_intervals(span: Interval, busy: list[Interval]) -> list[Interval]:
    """Remove busy intervals from a span.

    Args:
        span: The interval to carve up.
        busy: Disjoint busy intervals sorted by start (see :func:`merge_intervals`).

    Returns:
        The remaining free intervals in order.
    """
    free: list[Interval] = []
    cursor, end = span
    for busy_start, busy_end in busy:
        if busy_end <= cursor:
            continue
        if busy_start >= end:
            break
        if busy_start > cursor:
            free.append((cursor, busy_start))
        cursor = max(cursor, busy_end)
        if cursor >= end:
            break
    if cursor < end:
        free.append((cursor, end))
    return free


class SlotService:
    """Generates bookable slots and validates individual start times."""

    def __init__(self, policy: SchedulingPolicy | None = None, tz: ZoneInfo | None = None) -> None:
        """Create the service.

        Args:
            policy: Scheduling policy; defaults to the configured one.
            tz: Clinic time zone; defaults to the configured one.
        """
        self.policy = policy or get_clinic_config().scheduling
        self.tz = tz or clinic_tz()

    def _ceil_to_grid(self, instant: datetime) -> datetime:
        """Round an instant up to the next slot-grid boundary in clinic-local time.

        Args:
            instant: A timezone-aware instant.

        Returns:
            The first grid-aligned instant at or after ``instant``.
        """
        grid = self.policy.slot_grid_minutes
        if instant.second or instant.microsecond:
            instant = instant.replace(second=0, microsecond=0) + timedelta(minutes=1)
        local = instant.astimezone(self.tz)
        remainder = (local.hour * 60 + local.minute) % grid
        if remainder:
            instant += timedelta(minutes=grid - remainder)
        return instant

    def find_slots(
        self,
        db: Session,
        doctor_ids: Iterable[uuid.UUID],
        appointment_type: AppointmentType,
        window_start: datetime,
        window_end: datetime,
        now: datetime,
        *,
        enforce_lead: bool = True,
        exclude_appointment_ids: set[uuid.UUID] | None = None,
        patient_id: uuid.UUID | None = None,
    ) -> dict[uuid.UUID, list[Slot]]:
        """Find bookable slots for doctors within a window.

        The window is clamped to ``[now + min_lead, now + horizon]``. Only confirmed appointments
        block time. When ``patient_id`` is given, times that would overlap one of that patient's own
        confirmed visits (with any doctor) are left out, so they are never offered.

        Args:
            db: Database session.
            doctor_ids: Doctors to search.
            appointment_type: The appointment type being booked (duration and buffer).
            window_start: Earliest acceptable slot start.
            window_end: Exclusive upper bound for slot starts.
            now: The current instant.
            enforce_lead: If false, only past times are excluded (staff overrides).
            exclude_appointment_ids: Appointments to ignore, used when rescheduling.
            patient_id: The patient the slots are for, to skip times that clash with their visits.

        Returns:
            Slots per requested doctor, sorted by start (empty lists where none exist).
        """
        from clinic_agent.scheduling.conflicts import overlaps, patient_visit_intervals

        ids = list(dict.fromkeys(doctor_ids))
        result: dict[uuid.UUID, list[Slot]] = {doctor_id: [] for doctor_id in ids}
        lead = timedelta(minutes=self.policy.min_lead_minutes) if enforce_lead else timedelta(0)
        lo = max(window_start, now + lead)
        hi = min(window_end, now + timedelta(days=self.policy.horizon_days))
        if not ids or lo >= hi:
            return result

        duration = timedelta(minutes=appointment_type.duration_minutes)
        block = duration + timedelta(minutes=appointment_type.buffer_minutes)
        load_hi = hi + block

        rules: dict[uuid.UUID, list[AvailabilityRule]] = defaultdict(list)
        for rule in db.scalars(select(AvailabilityRule).where(AvailabilityRule.doctor_id.in_(ids))):
            rules[rule.doctor_id].append(rule)

        busy_raw: dict[uuid.UUID, list[Interval]] = defaultdict(list)
        for exception in db.scalars(
            select(AvailabilityException).where(
                AvailabilityException.doctor_id.in_(ids),
                AvailabilityException.start_at < load_hi,
                AvailabilityException.end_at > lo,
            )
        ):
            busy_raw[exception.doctor_id].append((exception.start_at, exception.end_at))
        appointment_query = select(Appointment).where(
            Appointment.doctor_id.in_(ids),
            Appointment.status == "confirmed",
            Appointment.start_at < load_hi,
            Appointment.blocked_until > lo,
        )
        if exclude_appointment_ids:
            appointment_query = appointment_query.where(
                Appointment.id.not_in(exclude_appointment_ids)
            )
        for appointment in db.scalars(appointment_query):
            busy_raw[appointment.doctor_id].append(
                (appointment.start_at, appointment.blocked_until)
            )

        patient_busy = (
            patient_visit_intervals(db, patient_id, lo, load_hi, exclude_appointment_ids)
            if patient_id is not None
            else []
        )
        first_day = lo.astimezone(self.tz).date()
        last_day = hi.astimezone(self.tz).date()
        grid = timedelta(minutes=self.policy.slot_grid_minutes)
        for doctor_id in ids:
            busy = merge_intervals(busy_raw[doctor_id])
            found: dict[datetime, Slot] = {}
            day = first_day
            while day <= last_day:
                for rule in rules[doctor_id]:
                    if rule.weekday != day.weekday() or rule.effective_from > day:
                        continue
                    if rule.effective_to is not None and rule.effective_to < day:
                        continue
                    span_start = local_to_utc(day, rule.start_local, self.tz)
                    span_end = local_to_utc(day, rule.end_local, self.tz)
                    if span_start is None or span_end is None or span_end <= span_start:
                        continue
                    for free_start, free_end in subtract_intervals((span_start, span_end), busy):
                        start = self._ceil_to_grid(max(free_start, lo))
                        while start < hi and start + block <= free_end:
                            if not overlaps(patient_busy, start, start + duration):
                                found[start] = Slot(
                                    doctor_id, start, start + duration, start + block
                                )
                            start += grid
                day += timedelta(days=1)
            result[doctor_id] = [found[start] for start in sorted(found)]
        return result

    def is_bookable(
        self,
        db: Session,
        doctor_id: uuid.UUID,
        appointment_type: AppointmentType,
        start_at: datetime,
        now: datetime,
        *,
        enforce_lead: bool = True,
        exclude_appointment_ids: set[uuid.UUID] | None = None,
    ) -> bool:
        """Check whether one start time is currently bookable.

        Used to revalidate a slot inside the booking transaction.

        Args:
            db: Database session.
            doctor_id: The doctor.
            appointment_type: The appointment type being booked.
            start_at: The requested start (UTC).
            now: The current instant.
            enforce_lead: If false, only past times are excluded (staff overrides).
            exclude_appointment_ids: Appointments to ignore, used when rescheduling.

        Returns:
            True if the start lies on the grid, inside working hours, clear of leave and other
            bookings, and within lead time and horizon.
        """
        slots = self.find_slots(
            db,
            [doctor_id],
            appointment_type,
            start_at,
            start_at + timedelta(seconds=1),
            now,
            enforce_lead=enforce_lead,
            exclude_appointment_ids=exclude_appointment_ids,
        )
        return any(slot.start_at == start_at for slot in slots[doctor_id])

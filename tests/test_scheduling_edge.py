"""Edge-case tests for slot generation: interval maths, daylight saving, lead time and buffers."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from hypothesis import given
from hypothesis import strategies as st
from sqlalchemy.orm import Session

from clinic_agent.clock import clinic_tz
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    Doctor,
)
from clinic_agent.scheduling.slots import (
    SlotService,
    local_to_utc,
    merge_intervals,
    subtract_intervals,
)
from clinic_agent.seed import seed_appointment_types
from tests.helpers import appointment_type, direct_visit, doctor_named, make_patient, seeded

BASE = datetime(2026, 1, 1, tzinfo=UTC)
NEW_YORK = ZoneInfo("America/New_York")
interval_lists = st.lists(st.tuples(st.integers(0, 600), st.integers(1, 80)), max_size=12).map(
    lambda pairs: [(BASE + timedelta(minutes=a), BASE + timedelta(minutes=a + d)) for a, d in pairs]
)


def _minutes(intervals: list[tuple[datetime, datetime]]) -> set[int]:
    """Expand intervals into the set of whole minutes they cover.

    Args:
        intervals: ``(start, end)`` intervals on minute boundaries.

    Returns:
        Minute offsets from ``BASE`` covered by any interval.
    """
    covered: set[int] = set()
    for start, end in intervals:
        first = int((start - BASE).total_seconds() // 60)
        last = int((end - BASE).total_seconds() // 60)
        covered.update(range(first, last))
    return covered


@given(interval_lists)
def test_merge_intervals_is_a_sorted_disjoint_union(raw: list) -> None:
    """Merging yields sorted, non-touching intervals covering exactly the same minutes."""
    merged = merge_intervals(raw)
    assert all(
        a_end < b_start for (_, a_end), (b_start, _) in zip(merged, merged[1:], strict=False)
    )
    assert _minutes(merged) == _minutes(raw)


@given(interval_lists, st.integers(0, 600), st.integers(1, 300))
def test_subtract_intervals_leaves_exactly_the_free_time(
    raw: list, offset: int, length: int
) -> None:
    """The free parts of a span are inside it, disjoint from busy time, and complete."""
    span = (BASE + timedelta(minutes=offset), BASE + timedelta(minutes=offset + length))
    busy = merge_intervals(raw)
    free = subtract_intervals(span, busy)
    free_minutes, busy_minutes, span_minutes = _minutes(free), _minutes(busy), _minutes([span])
    assert free_minutes <= span_minutes
    assert not free_minutes & busy_minutes
    assert free_minutes | (span_minutes & busy_minutes) == span_minutes


def test_local_times_across_daylight_saving_changes() -> None:
    """Non-existent local times are skipped; repeated ones resolve to the first occurrence."""
    assert local_to_utc(date(2026, 3, 8), time(2, 30), NEW_YORK) is None  # spring-forward gap
    first = local_to_utc(date(2026, 11, 1), time(1, 30), NEW_YORK)  # happens twice
    assert first == datetime(2026, 11, 1, 5, 30, tzinfo=UTC)  # the EDT occurrence
    assert local_to_utc(date(2026, 3, 9), time(9, 0), NEW_YORK) == datetime(
        2026, 3, 9, 13, 0, tzinfo=UTC
    )


def _sunday_doctor(db: Session, *blocks: tuple[time, time]) -> Doctor:
    """Create a doctor who works on Sundays during the given local blocks.

    Args:
        db: Database session.
        *blocks: ``(start, end)`` local working blocks.

    Returns:
        The doctor.
    """
    seed_appointment_types(db)
    doctor = Doctor(display_name="Dr. Sunday", focus_text="Weekend clinic")
    db.add(doctor)
    db.flush()
    for start, end in blocks:
        db.add(
            AvailabilityRule(
                doctor_id=doctor.id,
                weekday=6,
                start_local=start,
                end_local=end,
                effective_from=date(2026, 1, 1),
            )
        )
    db.flush()
    return doctor


def test_slots_on_the_spring_forward_day(db: Session) -> None:
    """On the 23-hour day there are no slots in the hour that does not exist."""
    doctor = _sunday_doctor(db, (time(1, 0), time(4, 0)), (time(2, 0), time(3, 30)))
    now = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    found = SlotService(tz=NEW_YORK).find_slots(
        db,
        [doctor.id],
        appointment_type(db),
        datetime(2026, 3, 8, 5, 0, tzinfo=UTC),
        datetime(2026, 3, 9, 4, 0, tzinfo=UTC),
        now,
    )[doctor.id]
    local = [s.start_at.astimezone(NEW_YORK).strftime("%H:%M") for s in found]
    assert local == ["01:00", "01:15", "01:30", "01:45", "03:00", "03:15", "03:30"]


def test_slots_on_the_fall_back_day(db: Session) -> None:
    """On the 25-hour day the repeated hour yields separate slots at distinct instants."""
    doctor = _sunday_doctor(db, (time(0, 30), time(3, 30)))
    now = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)
    found = SlotService(tz=NEW_YORK).find_slots(
        db,
        [doctor.id],
        appointment_type(db),
        datetime(2026, 11, 1, 4, 0, tzinfo=UTC),
        datetime(2026, 11, 2, 5, 0, tzinfo=UTC),
        now,
    )[doctor.id]
    local = [s.start_at.astimezone(NEW_YORK).strftime("%H:%M") for s in found]
    assert len(found) == 15 and len({s.start_at for s in found}) == 15
    assert local.count("01:30") == 2 and local[0] == "00:30" and local[-1] == "03:00"


def test_lead_time_grid_horizon_and_leave(db: Session) -> None:
    """Slots respect the minimum lead time, the grid, the horizon and leave."""
    seeded(db)
    rao, consult = doctor_named(db, "Dr. Anita Rao"), appointment_type(db)
    tz = clinic_tz()
    now = datetime(2026, 10, 19, 3, 30, tzinfo=UTC)  # Monday 09:00 in the clinic zone
    service = SlotService()
    slots = service.find_slots(db, [rao.id], consult, now, now + timedelta(days=60), now)[rao.id]
    assert slots and slots[0].start_at == now + timedelta(minutes=120)  # exactly the lead time
    assert all(s.start_at.astimezone(tz).minute % 15 == 0 for s in slots)
    assert max(s.start_at for s in slots) < now + timedelta(days=30)
    early = [s for s in slots if s.start_at < now + timedelta(minutes=120)]
    assert not early

    tuesday = date(2026, 10, 20)
    db.add(
        AvailabilityException(
            doctor_id=rao.id,
            start_at=datetime.combine(tuesday, time.min, tzinfo=tz),
            end_at=datetime.combine(tuesday + timedelta(days=1), time.min, tzinfo=tz),
            kind="leave",
        )
    )
    db.flush()
    after = service.find_slots(db, [rao.id], consult, now, now + timedelta(days=5), now)[rao.id]
    assert not [s for s in after if s.start_at.astimezone(tz).date() == tuesday]
    assert any(s.start_at.astimezone(tz).date() == date(2026, 10, 21) for s in after)

    assert service.is_bookable(db, rao.id, consult, slots[0].start_at, now)
    assert not service.is_bookable(
        db, rao.id, consult, slots[0].start_at + timedelta(minutes=5), now
    )
    assert not service.is_bookable(
        db, rao.id, consult, now + timedelta(minutes=90), now
    )  # too soon
    soon = now + timedelta(minutes=90)  # inside working hours, but inside the lead time
    assert service.is_bookable(db, rao.id, consult, soon, now, enforce_lead=False)  # staff override
    midnight = datetime(2026, 10, 21, 1, 0, tzinfo=UTC)  # 06:30 local, outside working hours
    assert not service.is_bookable(db, rao.id, consult, midnight, now)


def test_buffers_extend_the_blocked_time(db: Session) -> None:
    """After a visit with a buffer, the next slot starts only once the buffer has passed."""
    seeded(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    long_visit = AppointmentType(code="long", name="Long", duration_minutes=20, buffer_minutes=10)
    db.add(long_visit)
    db.flush()
    patient = make_patient(db)
    now = datetime(2026, 10, 19, 0, 0, tzinfo=UTC)
    tz = clinic_tz()
    nine = datetime(2026, 10, 21, 9, 0, tzinfo=tz).astimezone(UTC)  # Wednesday 09:00 local
    visit = direct_visit(db, patient, rao, nine, minutes=20, code="consultation")
    visit.blocked_until = visit.end_at + timedelta(minutes=10)
    db.commit()
    slots = SlotService().find_slots(
        db, [rao.id], long_visit, nine, nine + timedelta(hours=2), now
    )[rao.id]
    assert slots[0].start_at == nine + timedelta(minutes=30)  # 09:30, not 09:15 or 09:20
    assert slots[0].end_at - slots[0].start_at == timedelta(minutes=20)
    assert slots[0].blocked_until - slots[0].end_at == timedelta(minutes=10)
    assert isinstance(visit, Appointment)

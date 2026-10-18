"""Tests for the admin screens: doctors, weekly hours, time off and appointment types."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.admin import service
from clinic_agent.admin.service import DoctorInput
from clinic_agent.audit import actions
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import NotAuthorized, PolicyViolation
from clinic_agent.clock import utcnow
from clinic_agent.db.models import AuditEvent, Doctor, Specialty
from clinic_agent.scheduling.slots import SlotService
from tests.helpers import (
    appointment_type,
    direct_visit,
    doctor_named,
    login,
    make_patient,
    make_staff,
    new_client,
    seeded,
)

ALL_DAYS = {day: "09:00-12:00" for day in range(7)}
FOCUS = "Everyday illnesses such as coughs, colds, fevers and general health checks."


def _admin(db: Session) -> Actor:
    """Create an admin account.

    Args:
        db: Database session.

    Returns:
        The admin's actor.
    """
    return make_staff(db, "boss@example.com", role="admin")


def _profile(db: Session, name: str = "Dr. New Person") -> DoctorInput:
    """Build a valid doctor profile using the first specialty.

    Args:
        db: Database session.
        name: The doctor's name.

    Returns:
        A valid input.
    """
    specialty = db.scalars(select(Specialty).order_by(Specialty.name)).first()
    assert specialty is not None
    return DoctorInput(
        display_name=name,
        focus_text=FOCUS,
        specialty_ids=[specialty.id],
        primary_specialty_id=specialty.id,
    )


def _actions(db: Session) -> list[str]:
    """List recorded audit action names.

    Args:
        db: Database session.

    Returns:
        The actions in order.
    """
    return list(db.scalars(select(AuditEvent.action).order_by(AuditEvent.id)))


def test_staff_cannot_use_admin_services(db: Session) -> None:
    """Reception staff, who are not admins, are refused by the service layer itself."""
    seeded(db)
    staff = make_staff(db)
    with pytest.raises(NotAuthorized):
        service.create_doctor(db, staff, _profile(db))
    with pytest.raises(NotAuthorized):
        service.list_doctors(db, staff)


def test_new_doctor_gets_slots_only_after_hours_are_set(db: Session) -> None:
    """A doctor created by the admin is bookable once weekly hours exist, and it is audited."""
    seeded(db)
    admin = _admin(db)
    doctor = service.create_doctor(db, admin, _profile(db))
    now = utcnow()
    search = SlotService().find_slots
    kind = appointment_type(db)
    span = (now + timedelta(days=2), now + timedelta(days=9))
    assert not search(db, [doctor.id], kind, *span, now).get(doctor.id)

    service.set_weekly_hours(db, admin, doctor.id, ALL_DAYS)
    assert search(db, [doctor.id], kind, *span, now)[doctor.id]
    assert actions.ADMIN_DOCTOR_CREATED in _actions(db)
    assert actions.ADMIN_HOURS_UPDATED in _actions(db)


def test_profile_validation_and_duplicate_names(db: Session) -> None:
    """Bad profiles are refused with a message, and names stay unique ignoring case."""
    seeded(db)
    admin = _admin(db)
    bad = _profile(db)
    bad.focus_text = "too short"
    with pytest.raises(PolicyViolation):
        service.create_doctor(db, admin, bad)
    bad = _profile(db)
    bad.specialty_ids = []
    with pytest.raises(PolicyViolation):
        service.create_doctor(db, admin, bad)
    bad = _profile(db)
    bad.languages = "english-gb"
    with pytest.raises(PolicyViolation):
        service.create_doctor(db, admin, bad)
    service.create_doctor(db, admin, _profile(db, "Dr. Twin"))
    with pytest.raises(PolicyViolation):
        service.create_doctor(db, admin, _profile(db, "dr. twin"))


def test_editing_focus_text_resets_the_embedding_only_when_it_changes(db: Session) -> None:
    """The stored vector is cleared when the matching text changes, and kept otherwise."""
    seeded(db)
    admin = _admin(db)
    doctor = service.create_doctor(db, admin, _profile(db))
    doctor.focus_embedding = [0.1, 0.2]
    doctor.embedding_model = "m"
    db.flush()

    same = _profile(db)
    service.update_doctor(db, admin, doctor.id, same)
    assert doctor.focus_embedding == [0.1, 0.2]

    changed = _profile(db)
    changed.focus_text = FOCUS + " Also minor injuries and wound care."
    service.update_doctor(db, admin, doctor.id, changed)
    assert doctor.focus_embedding is None and doctor.embedding_model is None


def test_deactivated_doctor_is_not_matched(db: Session) -> None:
    """An inactive doctor no longer appears in the staff booking list."""
    from clinic_agent.staff.service import list_doctors

    seeded(db)
    admin = _admin(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    data = _profile(db, rao.display_name)
    data.is_active = False
    service.update_doctor(db, admin, rao.id, data)
    assert rao.id not in [d.id for d in list_doctors(db)]


def test_hours_change_reports_appointments_left_outside(db: Session) -> None:
    """Appointments that no longer fit the new hours are listed, not moved or cancelled."""
    seeded(db)
    admin = _admin(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    patient = make_patient(db)
    visit = direct_visit(db, patient, rao, utcnow() + timedelta(days=3))
    db.commit()

    leftover = service.set_weekly_hours(db, admin, rao.id, {})
    assert [a.id for a in leftover] == [visit.id]
    assert visit.status == "confirmed"
    everything = {day: "00:00-23:59" for day in range(7)}
    assert service.set_weekly_hours(db, admin, rao.id, everything) == []


@pytest.mark.parametrize("text", ["9-5", "12:00-09:00", "09:00-12:00, 11:00-13:00", "ab:cd-10:00"])
def test_invalid_hours_are_refused(db: Session, text: str) -> None:
    """Malformed, reversed and overlapping ranges are rejected without changing anything."""
    seeded(db)
    admin = _admin(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    with pytest.raises(PolicyViolation):
        service.set_weekly_hours(db, admin, rao.id, {0: text})
    assert service.doctor_detail(db, admin, rao.id).hours_by_weekday


def test_time_off_blocks_slots_and_can_be_removed(db: Session) -> None:
    """Added time off removes slots and lists clashes; removing it restores them."""
    seeded(db)
    admin = _admin(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    patient = make_patient(db)
    visit = direct_visit(db, patient, rao, utcnow() + timedelta(days=3))
    db.commit()
    first = (utcnow() + timedelta(days=1)).date()
    last = first + timedelta(days=10)

    clashes = service.add_time_off(
        db, admin, rao.id, first_day=first, last_day=last, kind="leave", note="Conference"
    )
    assert visit.id in [a.id for a in clashes]
    now = utcnow()
    window = (now + timedelta(days=2), now + timedelta(days=8))
    kind = appointment_type(db)
    assert not SlotService().find_slots(db, [rao.id], kind, *window, now).get(rao.id)

    detail = service.doctor_detail(db, admin, rao.id)
    mine = next(e for e in detail.time_off if e.note == "Conference")
    service.remove_time_off(db, admin, mine.id)
    assert SlotService().find_slots(db, [rao.id], kind, *window, now)[rao.id]
    assert actions.ADMIN_LEAVE_REMOVED in _actions(db)


def test_time_off_validation(db: Session) -> None:
    """Reversed dates, unknown kinds and absurd lengths are refused."""
    seeded(db)
    admin = _admin(db)
    rao = doctor_named(db, "Dr. Anita Rao")
    day = utcnow().date()
    for first, last, kind in (
        (day, day - timedelta(days=1), "leave"),
        (day, day, "holiday"),
        (day, day + timedelta(days=400), "leave"),
    ):
        with pytest.raises(PolicyViolation):
            service.add_time_off(
                db, admin, rao.id, first_day=first, last_day=last, kind=kind, note=""
            )


def test_appointment_type_change_applies_to_new_slots(db: Session) -> None:
    """A longer visit length changes the slot length offered afterwards."""
    seeded(db)
    admin = _admin(db)
    kind = appointment_type(db)
    service.update_appointment_type(
        db, admin, kind.id, name=kind.name, duration_minutes=45, buffer_minutes=5
    )
    rao = doctor_named(db, "Dr. Anita Rao")
    now = utcnow()
    slots = SlotService().find_slots(
        db, [rao.id], kind, now + timedelta(days=2), now + timedelta(days=9), now
    )[rao.id]
    assert slots[0].end_at - slots[0].start_at == timedelta(minutes=45)
    with pytest.raises(PolicyViolation):
        service.update_appointment_type(
            db, admin, kind.id, name=kind.name, duration_minutes=7, buffer_minutes=0
        )


def test_admin_pages_work_end_to_end(db: Session) -> None:
    """An admin can add a doctor, set hours and add time off through the pages."""
    seeded(db)
    make_staff(db, "boss@example.com", role="admin")
    client = new_client()
    login(client, "boss@example.com")
    assert client.get("/admin").status_code == 200
    assert client.get("/admin/doctors/new").status_code == 200

    specialty = db.scalars(select(Specialty).order_by(Specialty.name)).first()
    assert specialty is not None
    created = client.post(
        "/admin/doctors",
        data={
            "display_name": "Dr. Page Test",
            "focus_text": FOCUS,
            "specialty_ids": str(specialty.id),
            "primary_specialty_id": str(specialty.id),
            "languages": "en, hi",
            "is_active": "1",
        },
    )
    assert created.status_code == 303
    page = created.headers["location"]
    assert "Dr. Page Test" in client.get(page).text

    saved = client.post(f"{page}/hours", data={"hours_0": "09:00-12:00", "hours_2": "13:00-17:00"})
    assert saved.status_code == 200 and "Weekly hours saved" in saved.text
    bad = client.post(f"{page}/hours", data={"hours_0": "nonsense"})
    assert bad.status_code == 400

    day = utcnow().date() + timedelta(days=5)
    off = client.post(
        f"{page}/time-off",
        data={"first_day": day.isoformat(), "last_day": day.isoformat(), "kind": "leave"},
    )
    assert off.status_code == 200 and "Time off saved" in off.text
    doctor = db.scalar(select(Doctor).where(Doctor.display_name == "Dr. Page Test"))
    assert doctor is not None and doctor.languages == ["en", "hi"]

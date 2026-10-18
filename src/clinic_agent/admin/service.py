"""Admin operations on the clinic directory. Every function requires the ``admin`` role."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import NotAuthorized, NotFound, PolicyViolation
from clinic_agent.clock import clinic_tz, utcnow
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    Doctor,
    DoctorSpecialty,
    Specialty,
)
from clinic_agent.scheduling.leave import add_leave

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MAX_LEAVE_DAYS = 366


@dataclass
class DoctorInput:
    """The editable profile fields of a doctor, as submitted by the form.

    Attributes:
        display_name: Name shown to patients.
        title: Optional title, for example ``MD``.
        focus_text: Short plain description of what the doctor treats; embedded for matching.
        bio_text: Optional display-only biography (never used for ranking).
        years_experience: Optional years of experience.
        languages: Comma-separated language codes, for example ``en, hi``.
        specialty_ids: The specialties the doctor covers.
        primary_specialty_id: The primary one; must be among ``specialty_ids``.
        is_active: Whether patients can be matched to the doctor.
    """

    display_name: str
    focus_text: str
    specialty_ids: list[uuid.UUID]
    primary_specialty_id: uuid.UUID | None = None
    title: str = ""
    bio_text: str = ""
    years_experience: int | None = None
    languages: str = "en"
    is_active: bool = True


@dataclass
class DoctorDetail:
    """Everything the doctor admin page shows.

    Attributes:
        doctor: The doctor.
        specialty_ids: Ids of the covered specialties.
        primary_specialty_id: The primary specialty, if any.
        hours_by_weekday: Weekday index to the text shown in the hours form.
        time_off: Upcoming or current leave and blocked periods, soonest first.
        future_appointments: Count of confirmed appointments from now on.
    """

    doctor: Doctor
    specialty_ids: set[uuid.UUID]
    primary_specialty_id: uuid.UUID | None
    hours_by_weekday: dict[int, str]
    time_off: list[AvailabilityException]
    future_appointments: int


def _require_admin(actor: Actor) -> None:
    """Refuse anyone who is not an administrator.

    Args:
        actor: The acting user.

    Raises:
        NotAuthorized: If the actor is not an admin.
    """
    if actor.role != "admin":
        raise NotAuthorized()


def _sha(text: str) -> str:
    """Hash text for change detection (the same scheme the embedding index uses).

    Args:
        text: The text.

    Returns:
        The SHA-256 hex digest.
    """
    return hashlib.sha256(text.encode()).hexdigest()


def list_doctors(db: Session, actor: Actor) -> list[Doctor]:
    """List all doctors, active ones first.

    Args:
        db: Database session.
        actor: The acting admin.

    Returns:
        Every doctor ordered by status then name.
    """
    _require_admin(actor)
    return list(db.scalars(select(Doctor).order_by(Doctor.is_active.desc(), Doctor.display_name)))


def list_specialties(db: Session, actor: Actor) -> list[Specialty]:
    """List specialties by name.

    Args:
        db: Database session.
        actor: The acting admin.

    Returns:
        All specialties.
    """
    _require_admin(actor)
    return list(db.scalars(select(Specialty).order_by(Specialty.name)))


def list_appointment_types(db: Session, actor: Actor) -> list[AppointmentType]:
    """List appointment types by name.

    Args:
        db: Database session.
        actor: The acting admin.

    Returns:
        All appointment types.
    """
    _require_admin(actor)
    return list(db.scalars(select(AppointmentType).order_by(AppointmentType.name)))


def _parse_languages(raw: str) -> list[str]:
    """Split a comma-separated language list into clean lowercase codes.

    Args:
        raw: Text such as ``"en, hi"``.

    Returns:
        The distinct codes in order.

    Raises:
        PolicyViolation: If no language is given or a code is not 2-3 letters.
    """
    codes: list[str] = []
    for part in raw.split(","):
        code = part.strip().lower()
        if not code:
            continue
        if not (2 <= len(code) <= 3 and code.isalpha()):
            raise PolicyViolation(
                "bad_language", f"'{part.strip()}' is not a language code such as en or hi."
            )
        if code not in codes:
            codes.append(code)
    if not codes:
        raise PolicyViolation("bad_language", "Enter at least one language, for example en.")
    return codes


def _validate_profile(db: Session, data: DoctorInput) -> list[str]:
    """Validate a doctor profile and return the cleaned language codes.

    Args:
        db: Database session.
        data: The submitted profile.

    Returns:
        The cleaned language codes.

    Raises:
        PolicyViolation: If a field is missing, out of range or refers to unknown specialties.
    """
    if not data.display_name.strip():
        raise PolicyViolation("name_required", "The doctor needs a name.")
    if len(data.focus_text.strip()) < 20:
        raise PolicyViolation(
            "focus_short",
            "Describe what the doctor treats in a sentence or two (at least 20 characters); "
            "this text is what patients are matched against.",
        )
    if data.years_experience is not None and not 0 <= data.years_experience <= 70:
        raise PolicyViolation("bad_experience", "Years of experience must be between 0 and 70.")
    if not data.specialty_ids:
        raise PolicyViolation("specialty_required", "Choose at least one specialty.")
    if data.primary_specialty_id not in data.specialty_ids:
        raise PolicyViolation(
            "primary_required", "Choose a primary specialty from the ticked ones."
        )
    known = set(db.scalars(select(Specialty.id).where(Specialty.id.in_(data.specialty_ids))))
    if known != set(data.specialty_ids):
        raise PolicyViolation("specialty_unknown", "One of the chosen specialties does not exist.")
    return _parse_languages(data.languages)


def _apply_profile(db: Session, doctor: Doctor, data: DoctorInput, languages: list[str]) -> bool:
    """Copy the profile onto the doctor, resetting the embedding if the focus text changed.

    Args:
        db: Database session.
        doctor: The doctor row (may be new).
        data: The validated profile.
        languages: The cleaned language codes.

    Returns:
        True if the matching text changed, so the in-memory index must be rebuilt.
    """
    focus = data.focus_text.strip()
    new_hash = _sha(focus)
    changed = doctor.focus_hash != new_hash
    doctor.display_name = data.display_name.strip()
    doctor.title = data.title.strip() or None
    doctor.focus_text = focus
    doctor.bio_text = data.bio_text.strip() or None
    doctor.years_experience = data.years_experience
    doctor.languages = languages
    doctor.visit_modes = ["in_person"]
    doctor.is_active = data.is_active
    if changed:
        doctor.focus_embedding = None
        doctor.embedding_model = None
        doctor.focus_hash = new_hash
    db.flush()
    db.execute(delete(DoctorSpecialty).where(DoctorSpecialty.doctor_id == doctor.id))
    for specialty_id in data.specialty_ids:
        db.add(
            DoctorSpecialty(
                doctor_id=doctor.id,
                specialty_id=specialty_id,
                is_primary=specialty_id == data.primary_specialty_id,
            )
        )
    db.flush()
    return changed


def _reset_index() -> None:
    """Drop the in-memory matching index so the next match includes the change."""
    from clinic_agent.matching.index import invalidate_index

    invalidate_index()


def create_doctor(db: Session, actor: Actor, data: DoctorInput) -> Doctor:
    """Add a doctor. Weekly hours are set separately; until then no slots are offered.

    Args:
        db: Database session.
        actor: The acting admin.
        data: The profile.

    Returns:
        The new doctor.

    Raises:
        PolicyViolation: If the profile is invalid or the name is already used.
    """
    _require_admin(actor)
    languages = _validate_profile(db, data)
    name = data.display_name.strip()
    if db.scalar(select(Doctor.id).where(func.lower(Doctor.display_name) == name.lower())):
        raise PolicyViolation("name_taken", "A doctor with that name already exists.")
    doctor = Doctor(display_name=name, focus_text=data.focus_text.strip())
    db.add(doctor)
    _apply_profile(db, doctor, data, languages)
    AuditService.record(
        db, actor, actions.ADMIN_DOCTOR_CREATED, "doctor", doctor.id,
        metadata={"specialties": [str(s) for s in data.specialty_ids], "active": data.is_active},
    )  # fmt: skip
    _reset_index()
    return doctor


def update_doctor(db: Session, actor: Actor, doctor_id: uuid.UUID, data: DoctorInput) -> Doctor:
    """Change a doctor's profile, specialties and active flag.

    Args:
        db: Database session.
        actor: The acting admin.
        doctor_id: The doctor.
        data: The new profile.

    Returns:
        The updated doctor.

    Raises:
        NotFound: If the doctor does not exist.
        PolicyViolation: If the profile is invalid or the name belongs to another doctor.
    """
    _require_admin(actor)
    doctor = db.scalar(select(Doctor).where(Doctor.id == doctor_id).with_for_update())
    if doctor is None:
        raise NotFound("Doctor not found.")
    languages = _validate_profile(db, data)
    clash = db.scalar(
        select(Doctor.id).where(
            func.lower(Doctor.display_name) == data.display_name.strip().lower(),
            Doctor.id != doctor_id,
        )
    )
    if clash:
        raise PolicyViolation("name_taken", "Another doctor already has that name.")
    was_active = doctor.is_active
    reembedded = _apply_profile(db, doctor, data, languages)
    AuditService.record(
        db, actor, actions.ADMIN_DOCTOR_UPDATED, "doctor", doctor.id,
        metadata={
            "specialties": [str(s) for s in data.specialty_ids],
            "active": data.is_active,
            "activation_changed": was_active != data.is_active,
            "focus_changed": reembedded,
        },
    )  # fmt: skip
    _reset_index()
    return doctor


def parse_hours(text: str) -> list[tuple[time, time]]:
    """Parse one weekday's hours such as ``09:00-12:00, 14:00-17:00``.

    Args:
        text: The submitted text; blank means not working that day.

    Returns:
        The blocks sorted by start time.

    Raises:
        PolicyViolation: If a block is malformed, ends before it starts or overlaps another.
    """
    blocks: list[tuple[time, time]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            start_text, end_text = part.split("-")
            start, end = (
                time.fromisoformat(start_text.strip()),
                time.fromisoformat(end_text.strip()),
            )
        except ValueError:
            raise PolicyViolation(
                "bad_hours", f"'{part}' is not a time range. Use the form 09:00-12:00."
            ) from None
        if end <= start:
            raise PolicyViolation("bad_hours", f"'{part}' ends before it starts.")
        blocks.append((start, end))
    blocks.sort()
    for (_, first_end), (second_start, _) in zip(blocks, blocks[1:], strict=False):
        if second_start < first_end:
            raise PolicyViolation("bad_hours", "Time ranges on the same day must not overlap.")
    return blocks


def _outside_hours(
    appointments: list[Appointment], blocks: dict[int, list[tuple[time, time]]]
) -> list[Appointment]:
    """Pick the appointments that do not fit inside the given weekly hours.

    Args:
        appointments: Confirmed appointments to test.
        blocks: Working blocks by weekday index.

    Returns:
        The appointments whose local start and end are not inside one block.
    """
    tz = clinic_tz()
    outside: list[Appointment] = []
    for appointment in appointments:
        start, end = appointment.start_at.astimezone(tz), appointment.end_at.astimezone(tz)
        fits = start.date() == end.date() and any(
            block_start <= start.time() and end.time() <= block_end
            for block_start, block_end in blocks.get(start.weekday(), [])
        )
        if not fits:
            outside.append(appointment)
    return outside


def set_weekly_hours(
    db: Session,
    actor: Actor,
    doctor_id: uuid.UUID,
    hours: dict[int, str],
    *,
    today: date | None = None,
) -> list[Appointment]:
    """Replace a doctor's weekly working hours.

    Existing appointments are never moved or cancelled; those that no longer fit are returned
    so a person can decide what to do.

    Args:
        db: Database session.
        actor: The acting admin.
        doctor_id: The doctor.
        hours: Weekday index (0 = Monday) to the submitted text for that day.
        today: Clinic-local date the new hours start on; defaults to today.

    Returns:
        Future confirmed appointments that fall outside the new hours.

    Raises:
        NotFound: If the doctor does not exist.
        PolicyViolation: If any day's text is invalid.
    """
    _require_admin(actor)
    doctor = db.scalar(select(Doctor).where(Doctor.id == doctor_id).with_for_update())
    if doctor is None:
        raise NotFound("Doctor not found.")
    parsed = {weekday: parse_hours(hours.get(weekday, "")) for weekday in range(7)}
    today = today or datetime.now(clinic_tz()).date()
    db.execute(delete(AvailabilityRule).where(AvailabilityRule.doctor_id == doctor_id))
    for weekday, blocks in parsed.items():
        for start, end in blocks:
            db.add(
                AvailabilityRule(
                    doctor_id=doctor_id,
                    weekday=weekday,
                    start_local=start,
                    end_local=end,
                    effective_from=today,
                )
            )
    db.flush()
    AuditService.record(
        db, actor, actions.ADMIN_HOURS_UPDATED, "doctor", doctor_id,
        metadata={"blocks": sum(len(b) for b in parsed.values())},
    )  # fmt: skip
    upcoming = _future_confirmed(db, doctor_id)
    return _outside_hours(upcoming, parsed)


def _future_confirmed(db: Session, doctor_id: uuid.UUID) -> list[Appointment]:
    """Fetch a doctor's confirmed appointments that have not started yet.

    Args:
        db: Database session.
        doctor_id: The doctor.

    Returns:
        The appointments ordered by start.
    """
    return list(
        db.scalars(
            select(Appointment)
            .where(
                Appointment.doctor_id == doctor_id,
                Appointment.status == "confirmed",
                Appointment.start_at >= utcnow(),
            )
            .order_by(Appointment.start_at)
        )
    )


def add_time_off(
    db: Session,
    actor: Actor,
    doctor_id: uuid.UUID,
    *,
    first_day: date,
    last_day: date,
    kind: str,
    note: str,
) -> list[Appointment]:
    """Block whole clinic-local days for a doctor (inclusive) and report clashing appointments.

    Args:
        db: Database session.
        actor: The acting admin.
        doctor_id: The doctor.
        first_day: First blocked day.
        last_day: Last blocked day.
        kind: ``leave`` or ``blocked``.
        note: Optional short note; it is shown to staff, so it must not contain patient details.

    Returns:
        Confirmed appointments that overlap the period.

    Raises:
        PolicyViolation: If the dates are inconsistent or the kind is unknown.
    """
    _require_admin(actor)
    if kind not in ("leave", "blocked"):
        raise PolicyViolation("bad_kind", "Choose leave or blocked time.")
    if last_day < first_day:
        raise PolicyViolation("bad_dates", "The last day must not be before the first day.")
    if (last_day - first_day).days >= MAX_LEAVE_DAYS:
        raise PolicyViolation("bad_dates", "A single period can cover at most a year.")
    tz = clinic_tz()
    start_at = datetime.combine(first_day, time.min, tzinfo=tz).astimezone(UTC)
    end_at = datetime.combine(last_day + timedelta(days=1), time.min, tzinfo=tz).astimezone(UTC)
    return add_leave(
        db, actor, doctor_id=doctor_id, start_at=start_at, end_at=end_at, kind=kind,
        note=note.strip()[:200] or None,
    )  # fmt: skip


def remove_time_off(db: Session, actor: Actor, exception_id: uuid.UUID) -> uuid.UUID:
    """Delete a leave or blocked period.

    Args:
        db: Database session.
        actor: The acting admin.
        exception_id: The period to delete.

    Returns:
        The doctor it belonged to.

    Raises:
        NotFound: If the period does not exist.
    """
    _require_admin(actor)
    row = db.get(AvailabilityException, exception_id)
    if row is None:
        raise NotFound("That period was not found.")
    doctor_id = row.doctor_id
    db.delete(row)
    db.flush()
    AuditService.record(
        db, actor, actions.ADMIN_LEAVE_REMOVED, "availability_exception", exception_id,
        metadata={"doctor_id": str(doctor_id)},
    )  # fmt: skip
    return doctor_id


def doctor_detail(db: Session, actor: Actor, doctor_id: uuid.UUID) -> DoctorDetail:
    """Load a doctor with their specialties, hours text, upcoming time off and booking count.

    Args:
        db: Database session.
        actor: The acting admin.
        doctor_id: The doctor.

    Returns:
        The assembled detail.

    Raises:
        NotFound: If the doctor does not exist.
    """
    _require_admin(actor)
    doctor = db.get(Doctor, doctor_id)
    if doctor is None:
        raise NotFound("Doctor not found.")
    links = list(db.scalars(select(DoctorSpecialty).where(DoctorSpecialty.doctor_id == doctor_id)))
    rules = db.scalars(
        select(AvailabilityRule)
        .where(AvailabilityRule.doctor_id == doctor_id)
        .order_by(AvailabilityRule.weekday, AvailabilityRule.start_local)
    )
    by_day: dict[int, list[str]] = {}
    for rule in rules:
        block = f"{rule.start_local:%H:%M}-{rule.end_local:%H:%M}"
        by_day.setdefault(rule.weekday, []).append(block)
    time_off = list(
        db.scalars(
            select(AvailabilityException)
            .where(
                AvailabilityException.doctor_id == doctor_id,
                AvailabilityException.end_at >= utcnow(),
            )
            .order_by(AvailabilityException.start_at)
        )
    )
    return DoctorDetail(
        doctor=doctor,
        specialty_ids={link.specialty_id for link in links},
        primary_specialty_id=next((link.specialty_id for link in links if link.is_primary), None),
        hours_by_weekday={day: ", ".join(blocks) for day, blocks in by_day.items()},
        time_off=time_off,
        future_appointments=len(_future_confirmed(db, doctor_id)),
    )


def update_appointment_type(
    db: Session,
    actor: Actor,
    type_id: uuid.UUID,
    *,
    name: str,
    duration_minutes: int,
    buffer_minutes: int,
) -> AppointmentType:
    """Change an appointment type's name, length and buffer.

    Existing appointments keep their stored times; the change applies to new bookings.

    Args:
        db: Database session.
        actor: The acting admin.
        type_id: The appointment type.
        name: Display name.
        duration_minutes: Visit length, a positive multiple of 5 up to 240.
        buffer_minutes: Gap after the visit, 0 to 60.

    Returns:
        The updated type.

    Raises:
        NotFound: If the type does not exist.
        PolicyViolation: If a value is out of range.
    """
    _require_admin(actor)
    row = db.get(AppointmentType, type_id)
    if row is None:
        raise NotFound("Appointment type not found.")
    if not name.strip():
        raise PolicyViolation("name_required", "The appointment type needs a name.")
    if not (5 <= duration_minutes <= 240 and duration_minutes % 5 == 0):
        raise PolicyViolation("bad_duration", "Length must be a multiple of 5 minutes, up to 240.")
    if not 0 <= buffer_minutes <= 60:
        raise PolicyViolation("bad_buffer", "The buffer must be between 0 and 60 minutes.")
    row.name = name.strip()
    row.duration_minutes = duration_minutes
    row.buffer_minutes = buffer_minutes
    db.flush()
    AuditService.record(
        db, actor, actions.ADMIN_APPOINTMENT_TYPE_UPDATED, "appointment_type", row.id,
        metadata={"duration": duration_minutes, "buffer": buffer_minutes},
    )  # fmt: skip
    return row

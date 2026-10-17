"""Idempotent loading of reference data (specialties, doctors, hours) from ``config/``.

The seed data is synthetic and intended for development and demos. Embeddings are not computed
here; rows whose text changed have their embedding cleared so the embedding index recomputes it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from clinic_agent.auth.service import create_staff_user, register_patient
from clinic_agent.clock import clinic_tz
from clinic_agent.config import get_clinic_config, get_settings
from clinic_agent.db.models import (
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    Doctor,
    DoctorSpecialty,
    Specialty,
    SpecialtyExemplar,
    UserAccount,
)

DEMO_PASSWORD = "demo-password-1"
DEMO_PATIENT_EMAIL = "demo-patient@example.com"
DEMO_STAFF_EMAIL = "demo-staff@example.com"
SEED_NOTE_PREFIX = "seed:"


class SeedSpecialty(BaseModel):
    """A specialty entry in ``specialties.yaml``."""

    code: str
    name: str
    description: str
    min_age: int = 0
    max_age: int = 120
    preferred_min_age: int | None = None
    preferred_max_age: int | None = None
    is_default: bool = False
    exemplars: list[str] = Field(default_factory=list)


class SeedHours(BaseModel):
    """Working hours: weekdays (0 = Monday) and ``HH:MM-HH:MM`` blocks."""

    weekdays: list[int]
    blocks: list[str]


class SeedLeave(BaseModel):
    """A leave block placed relative to the seeding date so it is always upcoming."""

    starts_in_days: int
    days: int
    note: str = "leave"


class SeedDoctor(BaseModel):
    """A doctor entry in ``doctors.seed.yaml``."""

    display_name: str
    title: str | None = None
    specialties: list[str]
    languages: list[str] = Field(default_factory=lambda: ["en"])
    years_experience: int | None = None
    focus_text: str
    bio_text: str | None = None
    hours: list[SeedHours]
    leave: list[SeedLeave] = Field(default_factory=list)


@dataclass
class SeedSummary:
    """Counts of what a seed run touched.

    Attributes:
        appointment_types: Number of appointment types ensured.
        specialties: Number of specialties ensured.
        doctors: Number of doctors ensured.
        demo_users: Emails of demo accounts created in this run.
    """

    appointment_types: int = 0
    specialties: int = 0
    doctors: int = 0
    demo_users: list[str] | None = None


def _sha(text: str) -> str:
    """Hash text for change detection.

    Args:
        text: The text.

    Returns:
        The SHA-256 hex digest.
    """
    return hashlib.sha256(text.encode()).hexdigest()


def _load(path: Path, key: str) -> list[dict]:
    """Read a list from a seed YAML file.

    Args:
        path: The YAML file.
        key: Top-level key holding the list.

    Returns:
        The list of raw entries.
    """
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)[key]


def _parse_block(block: str) -> tuple[time, time]:
    """Parse an ``HH:MM-HH:MM`` working-hours block.

    Args:
        block: The block text.

    Returns:
        The start and end wall-clock times.
    """
    start, end = block.split("-")
    return time.fromisoformat(start), time.fromisoformat(end)


def seed_appointment_types(db: Session) -> int:
    """Upsert appointment types from ``clinic.yaml``.

    Args:
        db: Database session.

    Returns:
        The number of types ensured.
    """
    types = get_clinic_config().appointment_types
    for entry in types:
        row = db.scalar(select(AppointmentType).where(AppointmentType.code == entry.code))
        if row is None:
            row = AppointmentType(code=entry.code)
            db.add(row)
        row.name = entry.name
        row.duration_minutes = entry.duration_minutes
        row.buffer_minutes = entry.buffer_minutes
        row.is_followup = entry.is_followup
    db.flush()
    return len(types)


def seed_specialties(db: Session, config_dir: Path) -> dict[str, Specialty]:
    """Upsert specialties and their exemplar phrases.

    Args:
        db: Database session.
        config_dir: Directory containing ``specialties.yaml``.

    Returns:
        The specialties by code.
    """
    entries = [
        SeedSpecialty(**raw) for raw in _load(config_dir / "specialties.yaml", "specialties")
    ]
    result: dict[str, Specialty] = {}
    for entry in entries:
        row = db.scalar(select(Specialty).where(Specialty.code == entry.code))
        if row is None:
            row = Specialty(code=entry.code)
            db.add(row)
        row.name = entry.name
        row.description = entry.description
        row.min_age = entry.min_age
        row.max_age = entry.max_age
        row.preferred_min_age = entry.preferred_min_age
        row.preferred_max_age = entry.preferred_max_age
        row.is_default = entry.is_default
        db.flush()
        wanted = {_sha(text): text for text in entry.exemplars}
        existing = {
            ex.text_hash: ex
            for ex in db.scalars(
                select(SpecialtyExemplar).where(SpecialtyExemplar.specialty_id == row.id)
            )
        }
        for text_hash, exemplar in existing.items():
            if text_hash not in wanted:
                db.delete(exemplar)
        for text_hash, text in wanted.items():
            if text_hash not in existing:
                db.add(SpecialtyExemplar(specialty_id=row.id, text=text, text_hash=text_hash))
        result[entry.code] = row
    db.flush()
    return result


def seed_doctors(
    db: Session, config_dir: Path, specialties: dict[str, Specialty], today: date
) -> int:
    """Upsert doctors, their specialties, weekly hours and seeded leave.

    Args:
        db: Database session.
        config_dir: Directory containing ``doctors.seed.yaml``.
        specialties: Specialties by code (from :func:`seed_specialties`).
        today: The clinic-local date used for rule effective dates and relative leave.

    Returns:
        The number of doctors ensured.
    """
    tz = clinic_tz()
    entries = [SeedDoctor(**raw) for raw in _load(config_dir / "doctors.seed.yaml", "doctors")]
    for entry in entries:
        doctor = db.scalar(select(Doctor).where(Doctor.display_name == entry.display_name))
        if doctor is None:
            doctor = Doctor(display_name=entry.display_name, focus_text=entry.focus_text)
            db.add(doctor)
        new_hash = _sha(entry.focus_text)
        if doctor.focus_hash != new_hash:
            doctor.focus_embedding = None
            doctor.embedding_model = None
        doctor.title = entry.title
        doctor.focus_text = entry.focus_text
        doctor.focus_hash = new_hash
        doctor.bio_text = entry.bio_text
        doctor.years_experience = entry.years_experience
        doctor.languages = entry.languages
        doctor.visit_modes = ["in_person"]
        doctor.is_active = True
        db.flush()

        db.execute(delete(DoctorSpecialty).where(DoctorSpecialty.doctor_id == doctor.id))
        for index, code in enumerate(entry.specialties):
            db.add(
                DoctorSpecialty(
                    doctor_id=doctor.id, specialty_id=specialties[code].id, is_primary=index == 0
                )
            )

        db.execute(delete(AvailabilityRule).where(AvailabilityRule.doctor_id == doctor.id))
        for hours in entry.hours:
            for weekday in hours.weekdays:
                for block in hours.blocks:
                    start, end = _parse_block(block)
                    db.add(
                        AvailabilityRule(
                            doctor_id=doctor.id,
                            weekday=weekday,
                            start_local=start,
                            end_local=end,
                            effective_from=today,
                        )
                    )

        db.execute(
            delete(AvailabilityException).where(
                AvailabilityException.doctor_id == doctor.id,
                AvailabilityException.note.like(f"{SEED_NOTE_PREFIX}%"),
            )
        )
        for leave in entry.leave:
            first_day = today + timedelta(days=leave.starts_in_days)
            start_at = datetime.combine(first_day, time.min, tzinfo=tz)
            end_at = start_at + timedelta(days=leave.days)
            note = (
                leave.note
                if leave.note.startswith(SEED_NOTE_PREFIX)
                else (f"{SEED_NOTE_PREFIX} {leave.note}")
            )
            db.add(
                AvailabilityException(
                    doctor_id=doctor.id, start_at=start_at, end_at=end_at, kind="leave", note=note
                )
            )
    db.flush()
    return len(entries)


def seed_demo_users(db: Session) -> list[str]:
    """Create the demo patient and staff accounts if they do not exist (development only).

    Args:
        db: Database session.

    Returns:
        Emails of the accounts created in this call.
    """
    created: list[str] = []
    if db.scalar(select(UserAccount.id).where(UserAccount.email == DEMO_PATIENT_EMAIL)) is None:
        register_patient(
            db,
            email=DEMO_PATIENT_EMAIL,
            password=DEMO_PASSWORD,
            full_name="Demo Patient",
            date_of_birth=date(1990, 1, 15),
            phone="+91 90000 00000",
        )
        created.append(DEMO_PATIENT_EMAIL)
    if db.scalar(select(UserAccount.id).where(UserAccount.email == DEMO_STAFF_EMAIL)) is None:
        create_staff_user(db, email=DEMO_STAFF_EMAIL, password=DEMO_PASSWORD, role="staff")
        created.append(DEMO_STAFF_EMAIL)
    return created


def seed_all(
    db: Session,
    *,
    today: date | None = None,
    demo_users: bool | None = None,
    compute_embeddings: bool = False,
) -> SeedSummary:
    """Load all reference data; safe to run repeatedly.

    Args:
        db: Database session (the caller commits).
        today: Clinic-local date for rule effective dates; defaults to today in the clinic zone.
        demo_users: Whether to create demo accounts; defaults to true only in ``dev``.
        compute_embeddings: Whether to compute and store embeddings for new or changed text.

    Returns:
        A summary of what was ensured.
    """
    settings = get_settings()
    today = today or datetime.now(clinic_tz()).date()
    summary = SeedSummary()
    summary.appointment_types = seed_appointment_types(db)
    specialties = seed_specialties(db, settings.config_dir)
    summary.specialties = len(specialties)
    summary.doctors = seed_doctors(db, settings.config_dir, specialties, today)
    if compute_embeddings:
        from clinic_agent.matching.embeddings import get_embedder
        from clinic_agent.matching.index import ensure_embeddings, invalidate_index

        ensure_embeddings(db, get_embedder())
        invalidate_index()
    if demo_users if demo_users is not None else settings.environment == "dev":
        summary.demo_users = seed_demo_users(db)
    return summary

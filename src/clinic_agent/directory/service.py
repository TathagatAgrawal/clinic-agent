"""Read-only views of the doctor directory shared by pickers, offers and the doctors page."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.db.models import Doctor, DoctorSpecialty, Specialty

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "gu": "Gujarati",
    "ml": "Malayalam",
    "pa": "Punjabi",
}


@dataclass
class DoctorCard:
    """What the doctors page shows for one doctor.

    Attributes:
        doctor: The doctor.
        specialties: Specialty names, primary first.
    """

    doctor: Doctor
    specialties: list[str]


def language_names(codes: list[str]) -> str:
    """Turn language codes into a readable list.

    Args:
        codes: Codes such as ``["en", "hi"]``.

    Returns:
        For example ``English, Hindi``; unknown codes are shown as given.
    """
    return ", ".join(LANGUAGE_NAMES.get(code, code) for code in codes)


def specialty_names(db: Session) -> dict[uuid.UUID, list[str]]:
    """Map every doctor to their specialty names, primary first.

    Args:
        db: Database session.

    Returns:
        Doctor id to specialty names.
    """
    rows = db.execute(
        select(DoctorSpecialty.doctor_id, Specialty.name)
        .join(Specialty, Specialty.id == DoctorSpecialty.specialty_id)
        .order_by(DoctorSpecialty.is_primary.desc(), Specialty.name)
    )
    names: dict[uuid.UUID, list[str]] = {}
    for doctor_id, name in rows:
        names.setdefault(doctor_id, []).append(name)
    return names


def doctor_labels(db: Session) -> dict[uuid.UUID, str]:
    """Build the text shown for each doctor in pickers: name, title and specialties.

    Args:
        db: Database session.

    Returns:
        Doctor id to a label such as ``Dr. Anita Rao, MD – General Medicine``.
    """
    names = specialty_names(db)
    labels: dict[uuid.UUID, str] = {}
    for doctor in db.scalars(select(Doctor)):
        label = doctor.display_name + (f", {doctor.title}" if doctor.title else "")
        if names.get(doctor.id):
            label += " – " + ", ".join(names[doctor.id])
        labels[doctor.id] = label
    return labels


def active_cards(db: Session) -> list[DoctorCard]:
    """List active doctors with their specialties for the doctors page.

    Args:
        db: Database session.

    Returns:
        One card per active doctor, ordered by name.
    """
    names = specialty_names(db)
    doctors = db.scalars(
        select(Doctor).where(Doctor.is_active.is_(True)).order_by(Doctor.display_name)
    )
    return [DoctorCard(doctor, names.get(doctor.id, [])) for doctor in doctors]

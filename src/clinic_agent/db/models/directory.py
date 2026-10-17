"""Clinical directory models: specialties, doctors, appointment types and availability."""

from __future__ import annotations

import uuid
from datetime import date, datetime, time

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, text
from sqlalchemy.dialects.postgresql import ARRAY, REAL
from sqlalchemy.orm import Mapped, mapped_column, relationship

from clinic_agent.db.base import Base, created_at_col, in_list, updated_at_col, uuid_pk

AVAILABILITY_EXCEPTION_KINDS = ("leave", "blocked")


class Specialty(Base):
    """A clinical specialty with age rules; exactly one is the default (General Medicine)."""

    __tablename__ = "specialty"
    __table_args__ = (
        Index(
            "uq_specialty_single_default",
            "is_default",
            unique=True,
            postgresql_where=text("is_default"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    code: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    min_age: Mapped[int] = mapped_column(default=0, server_default="0")
    max_age: Mapped[int] = mapped_column(default=120, server_default="120")
    preferred_min_age: Mapped[int | None]
    preferred_max_age: Mapped[int | None]
    is_default: Mapped[bool] = mapped_column(default=False, server_default="false")
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    exemplars: Mapped[list[SpecialtyExemplar]] = relationship(back_populates="specialty")


class SpecialtyExemplar(Base):
    """A patient-language example phrase for a specialty, stored with its embedding."""

    __tablename__ = "specialty_exemplar"

    id: Mapped[uuid.UUID] = uuid_pk()
    specialty_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("specialty.id", ondelete="CASCADE"))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(ARRAY(REAL))
    embedding_model: Mapped[str | None] = mapped_column(Text)
    text_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_col()

    specialty: Mapped[Specialty] = relationship(back_populates="exemplars")


class Doctor(Base):
    """A clinician. ``focus_text`` is embedded for matching; ``bio_text`` is display-only."""

    __tablename__ = "doctor"

    id: Mapped[uuid.UUID] = uuid_pk()
    display_name: Mapped[str] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text)
    focus_text: Mapped[str] = mapped_column(Text)
    bio_text: Mapped[str | None] = mapped_column(Text)
    years_experience: Mapped[int | None]
    languages: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{en}'"))
    visit_modes: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=text("'{in_person}'")
    )
    is_active: Mapped[bool] = mapped_column(default=True, server_default="true")
    focus_embedding: Mapped[list[float] | None] = mapped_column(ARRAY(REAL))
    embedding_model: Mapped[str | None] = mapped_column(Text)
    focus_hash: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    specialties: Mapped[list[DoctorSpecialty]] = relationship(back_populates="doctor")
    availability_rules: Mapped[list[AvailabilityRule]] = relationship(back_populates="doctor")


class DoctorSpecialty(Base):
    """Association between a doctor and a specialty they cover."""

    __tablename__ = "doctor_specialty"

    doctor_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("doctor.id", ondelete="CASCADE"), primary_key=True
    )
    specialty_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("specialty.id", ondelete="CASCADE"), primary_key=True
    )
    is_primary: Mapped[bool] = mapped_column(default=False, server_default="false")

    doctor: Mapped[Doctor] = relationship(back_populates="specialties")
    specialty: Mapped[Specialty] = relationship()


class AppointmentType(Base):
    """An appointment type such as consultation or follow-up, with duration and buffer."""

    __tablename__ = "appointment_type"

    id: Mapped[uuid.UUID] = uuid_pk()
    code: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)
    duration_minutes: Mapped[int]
    buffer_minutes: Mapped[int] = mapped_column(default=0, server_default="0")
    is_followup: Mapped[bool] = mapped_column(default=False, server_default="false")
    created_at: Mapped[datetime] = created_at_col()


class AvailabilityRule(Base):
    """Recurring weekly working hours for a doctor, in clinic-local wall-clock time."""

    __tablename__ = "availability_rule"
    __table_args__ = (
        CheckConstraint("weekday BETWEEN 0 AND 6", name="weekday"),
        CheckConstraint("end_local > start_local", name="time_order"),
        Index("ix_availability_rule_doctor_weekday", "doctor_id", "weekday"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctor.id", ondelete="CASCADE"))
    weekday: Mapped[int] = mapped_column()
    start_local: Mapped[time]
    end_local: Mapped[time]
    effective_from: Mapped[date]
    effective_to: Mapped[date | None]
    created_at: Mapped[datetime] = created_at_col()

    doctor: Mapped[Doctor] = relationship(back_populates="availability_rules")


class AvailabilityException(Base):
    """A leave or blocked period that removes availability for a doctor."""

    __tablename__ = "availability_exception"
    __table_args__ = (
        CheckConstraint("end_at > start_at", name="time_order"),
        CheckConstraint(in_list("kind", AVAILABILITY_EXCEPTION_KINDS), name="kind"),
        Index("ix_availability_exception_doctor_start", "doctor_id", "start_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctor.id", ondelete="CASCADE"))
    start_at: Mapped[datetime]
    end_at: Mapped[datetime]
    kind: Mapped[str] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("user_account.id"))
    created_at: Mapped[datetime] = created_at_col()

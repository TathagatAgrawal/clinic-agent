"""Appointment model.

The database-level overlap guards (``EXCLUDE USING gist`` constraints on doctor and patient time
ranges) are created in the Alembic migration as raw SQL because they are not expressible portably
in the ORM metadata.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from clinic_agent.db.base import Base, created_at_col, in_list, updated_at_col, uuid_pk
from clinic_agent.db.models.directory import AppointmentType, Doctor
from clinic_agent.db.models.identity import Patient

APPOINTMENT_STATUSES = ("confirmed", "cancelled", "completed", "no_show", "rescheduled")


class Appointment(Base):
    """A booked visit between a patient and a doctor.

    A reschedule is a chain: the successor is ``confirmed`` with ``rescheduled_from_id`` set and the
    predecessor becomes ``rescheduled`` with ``rescheduled_to_id`` set.
    """

    __tablename__ = "appointment"
    __table_args__ = (
        CheckConstraint(in_list("status", APPOINTMENT_STATUSES), name="status"),
        CheckConstraint("end_at > start_at AND blocked_until >= end_at", name="time_order"),
        Index("ix_appointment_doctor_start", "doctor_id", "start_at"),
        Index("ix_appointment_patient_start", "patient_id", "start_at"),
        Index("ix_appointment_status_start", "status", "start_at"),
        Index("ix_appointment_parent", "parent_appointment_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patient.id"))
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctor.id"))
    appointment_type_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("appointment_type.id"))
    start_at: Mapped[datetime]
    end_at: Mapped[datetime]
    blocked_until: Mapped[datetime]
    status: Mapped[str] = mapped_column(Text, default="confirmed", server_default="confirmed")
    visit_mode: Mapped[str] = mapped_column(Text, default="in_person", server_default="in_person")
    parent_appointment_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("appointment.id"))
    rescheduled_from_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("appointment.id"))
    rescheduled_to_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("appointment.id"))
    intake_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("intake.id"))
    idempotency_key: Mapped[str] = mapped_column(Text, unique=True)
    checked_in_at: Mapped[datetime | None]
    cancelled_at: Mapped[datetime | None]
    cancelled_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("user_account.id"))
    status_reason: Mapped[str | None] = mapped_column(Text)
    booked_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("user_account.id"))
    version: Mapped[int] = mapped_column(default=1, server_default="1")
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    patient: Mapped[Patient] = relationship()
    doctor: Mapped[Doctor] = relationship()
    appointment_type: Mapped[AppointmentType] = relationship()

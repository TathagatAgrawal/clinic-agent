"""Operational models: staff handoff queue, notification outbox and the append-only audit log."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from clinic_agent.db.base import Base, created_at_col, in_list, updated_at_col, uuid_pk

HANDOFF_REASONS = (
    "urgent_flag",
    "review_flag",
    "low_confidence",
    "no_slots",
    "followup_no_slots",
    "patient_requested",
    "other",
)
HANDOFF_STATUSES = ("open", "in_progress", "resolved")
NOTIFICATION_KINDS = ("booked", "cancelled", "rescheduled", "status_changed")


class HandoffRequest(Base):
    """A case that needs a person: red flags, no slots, low confidence or a patient request."""

    __tablename__ = "handoff_request"
    __table_args__ = (
        CheckConstraint(in_list("reason", HANDOFF_REASONS), name="reason"),
        CheckConstraint(in_list("status", HANDOFF_STATUSES), name="status"),
        Index("ix_handoff_request_status_created", "status", "created_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patient.id"))
    intake_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("intake.id"))
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="open", server_default="open")
    assigned_to: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("user_account.id"))
    resolution_note: Mapped[str | None] = mapped_column(Text)
    resolved_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class Notification(Base):
    """A transactional outbox row; in v1 the only consumer is the in-app notice list."""

    __tablename__ = "notification"
    __table_args__ = (
        CheckConstraint(in_list("kind", NOTIFICATION_KINDS), name="kind"),
        Index("ix_notification_patient_status", "patient_id", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patient.id"))
    appointment_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("appointment.id"))
    kind: Mapped[str] = mapped_column(Text)
    channel: Mapped[str] = mapped_column(Text, default="in_app", server_default="in_app")
    status: Mapped[str] = mapped_column(Text, default="pending", server_default="pending")
    attempts: Mapped[int] = mapped_column(default=0, server_default="0")
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    delivered_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = created_at_col()


class AuditEvent(Base):
    """An append-only record of an action; a database trigger forbids UPDATE and DELETE."""

    __tablename__ = "audit_event"
    __table_args__ = (
        Index("ix_audit_event_entity", "entity_type", "entity_id"),
        Index("ix_audit_event_occurred_at", "occurred_at"),
        Index("ix_audit_event_actor", "actor_user_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    occurred_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    actor_user_id: Mapped[uuid.UUID | None]
    actor_role: Mapped[str] = mapped_column(Text)
    action: Mapped[str] = mapped_column(Text)
    entity_type: Mapped[str] = mapped_column(Text)
    entity_id: Mapped[uuid.UUID | None]
    reason: Mapped[str | None] = mapped_column(Text)
    request_id: Mapped[str] = mapped_column(Text)
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'::jsonb")
    )

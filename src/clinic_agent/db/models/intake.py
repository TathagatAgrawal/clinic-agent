"""Intake workflow models: the intake itself, routing decisions and slot offers.

There is no conversation or chat-message table; the :class:`Intake` row holds all workflow state.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from clinic_agent.db.base import Base, created_at_col, in_list, updated_at_col, uuid_pk

INTAKE_KINDS = ("new", "followup")
INTAKE_STATUSES = (
    "needs_clarification",
    "awaiting_confirm",
    "confirmed",
    "offers_ready",
    "booked",
    "escalated",
    "abandoned",
    "superseded",
)
DURATION_BUCKETS = ("today", "1-3_days", "4-7_days", "1-4_weeks", "over_a_month", "not_sure")
SEVERITIES = ("mild", "moderate", "severe", "unspecified")
CONFIDENCES = ("low", "medium", "high")
SAFETY_DISPOSITIONS = ("routine", "review", "urgent")
ROUTING_OUTCOMES = ("matched", "matched_reranked", "default_specialty", "no_slots", "handoff")
OFFER_STATUSES = ("open", "booked", "expired", "superseded")


class Intake(Base):
    """A patient's intake submission and its workflow state through to booking or escalation."""

    __tablename__ = "intake"
    __table_args__ = (
        CheckConstraint(in_list("kind", INTAKE_KINDS), name="kind"),
        CheckConstraint(in_list("status", INTAKE_STATUSES), name="status"),
        CheckConstraint(in_list("duration_bucket", DURATION_BUCKETS), name="duration_bucket"),
        CheckConstraint(in_list("severity", SEVERITIES), name="severity"),
        CheckConstraint(
            in_list("clarification_source", ("llm", "fixed")), name="clarification_source"
        ),
        CheckConstraint(in_list("enrichment_source", ("llm", "raw")), name="enrichment_source"),
        CheckConstraint(
            in_list("extraction_confidence", CONFIDENCES), name="extraction_confidence"
        ),
        CheckConstraint(
            in_list("safety_disposition", SAFETY_DISPOSITIONS), name="safety_disposition"
        ),
        Index("ix_intake_patient_status", "patient_id", "status"),
        Index("ix_intake_status_activity", "status", "last_activity_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patient.id"))
    kind: Mapped[str] = mapped_column(Text)
    parent_appointment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(
            "appointment.id", use_alter=True, name="fk_intake_parent_appointment_id_appointment"
        )
    )
    status: Mapped[str] = mapped_column(Text)

    patient_wording: Mapped[str] = mapped_column(Text)
    clarification_question: Mapped[str | None] = mapped_column(Text)
    clarification_source: Mapped[str | None] = mapped_column(Text)
    clarification_answer: Mapped[str | None] = mapped_column(Text)
    clarification_skipped: Mapped[bool] = mapped_column(default=False, server_default="false")
    duration_bucket: Mapped[str | None] = mapped_column(Text)
    severity: Mapped[str | None] = mapped_column(Text)
    time_preferences: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )
    language_preference: Mapped[str | None] = mapped_column(Text)
    requested_doctor_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("doctor.id"))

    concern_summary: Mapped[str] = mapped_column(Text)
    symptoms: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    enrichment_source: Mapped[str] = mapped_column(Text)
    extraction_confidence: Mapped[str | None] = mapped_column(Text)
    llm_calls: Mapped[int] = mapped_column(default=0, server_default="0")
    enrichment_prompt: Mapped[str | None] = mapped_column(Text)
    enrichment_prompt_hash: Mapped[str | None] = mapped_column(Text)
    enrichment_model: Mapped[str | None] = mapped_column(Text)
    safety_disposition: Mapped[str] = mapped_column(Text)
    safety_rule_ids: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    llm_red_flag_hint: Mapped[bool] = mapped_column(default=False, server_default="false")

    confirmed_at: Mapped[datetime | None]
    last_activity_at: Mapped[datetime]
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class RoutingDecision(Base):
    """The recorded outcome and explanation of one matching run (contains no symptom text)."""

    __tablename__ = "routing_decision"
    __table_args__ = (CheckConstraint(in_list("outcome", ROUTING_OUTCOMES), name="outcome"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    intake_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("intake.id"))
    policy_version: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[str] = mapped_column(Text)
    reason_codes: Mapped[list[str]] = mapped_column(ARRAY(Text))
    specialty_scores: Mapped[dict[str, Any]] = mapped_column(JSONB)
    doctor_scores: Mapped[dict[str, Any]] = mapped_column(JSONB)
    rerank: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    patient_age_band: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_col()


class SlotOffer(Base):
    """A persisted, server-generated slot offer tied to an intake or a rescheduling appointment."""

    __tablename__ = "slot_offer"
    __table_args__ = (
        CheckConstraint(
            "(intake_id IS NOT NULL) <> (rescheduling_appointment_id IS NOT NULL)",
            name="exactly_one_source",
        ),
        CheckConstraint(in_list("status", OFFER_STATUSES), name="status"),
        Index("ix_slot_offer_intake_status", "intake_id", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    intake_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("intake.id"))
    rescheduling_appointment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("appointment.id")
    )
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patient.id"))
    routing_decision_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("routing_decision.id"))
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctor.id"))
    appointment_type_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("appointment_type.id"))
    start_at: Mapped[datetime]
    rank: Mapped[int] = mapped_column()
    reason_text: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime]
    status: Mapped[str] = mapped_column(Text, default="open", server_default="open")
    appointment_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("appointment.id"))
    created_at: Mapped[datetime] = created_at_col()

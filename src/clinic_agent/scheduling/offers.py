"""Persisted slot offers: server-generated options a user chooses from.

Offers are not holds. They only record which options were shown so that a later selection can be
trusted (the client sends an offer id, never a free-form doctor and time) and are revalidated by the
booking service at confirmation.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import or_, update
from sqlalchemy.orm import Session

from clinic_agent.db.models import SlotOffer


@dataclass(frozen=True)
class OfferDraft:
    """An offer to be persisted.

    Attributes:
        doctor_id: Offered doctor.
        appointment_type_id: Offered appointment type.
        start_at: Offered start (UTC).
        reason_text: Plain-language explanation shown with the offer.
    """

    doctor_id: uuid.UUID
    appointment_type_id: uuid.UUID
    start_at: datetime
    reason_text: str


def persist_offers(
    db: Session,
    *,
    patient_id: uuid.UUID,
    drafts: list[OfferDraft],
    now: datetime,
    ttl_minutes: int,
    intake_id: uuid.UUID | None = None,
    rescheduling_appointment_id: uuid.UUID | None = None,
    routing_decision_id: uuid.UUID | None = None,
) -> list[SlotOffer]:
    """Supersede earlier open offers for the same source and store new ones.

    Exactly one of ``intake_id`` and ``rescheduling_appointment_id`` must be given.

    Args:
        db: Database session.
        patient_id: The patient the offers are for.
        drafts: Offers in rank order.
        now: The current instant.
        ttl_minutes: Minutes until the offers expire.
        intake_id: The intake the offers belong to.
        rescheduling_appointment_id: The appointment being rescheduled.
        routing_decision_id: The routing decision that produced the offers, if any.

    Returns:
        The stored offers, ranked from 1.

    Raises:
        ValueError: If not exactly one source is given.
    """
    if (intake_id is None) == (rescheduling_appointment_id is None):
        raise ValueError("Exactly one of intake_id and rescheduling_appointment_id is required")
    conditions = []
    if intake_id is not None:
        conditions.append(SlotOffer.intake_id == intake_id)
    if rescheduling_appointment_id is not None:
        conditions.append(SlotOffer.rescheduling_appointment_id == rescheduling_appointment_id)
    db.execute(
        update(SlotOffer)
        .where(SlotOffer.status == "open", or_(*conditions))
        .values(status="superseded")
    )
    offers = [
        SlotOffer(
            intake_id=intake_id,
            rescheduling_appointment_id=rescheduling_appointment_id,
            patient_id=patient_id,
            routing_decision_id=routing_decision_id,
            doctor_id=draft.doctor_id,
            appointment_type_id=draft.appointment_type_id,
            start_at=draft.start_at,
            rank=index,
            reason_text=draft.reason_text,
            expires_at=now + timedelta(minutes=ttl_minutes),
            status="open",
        )
        for index, draft in enumerate(drafts, start=1)
    ]
    db.add_all(offers)
    db.flush()
    return offers

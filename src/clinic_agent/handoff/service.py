"""Creating and working handoff requests."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import InvalidTransition, NotAuthorized, NotFound, PolicyViolation
from clinic_agent.clock import utcnow
from clinic_agent.db.models import HandoffRequest, Intake, Patient, UserAccount

OPEN_STATUSES = ("open", "in_progress")
REASON_LABELS = {
    "urgent_flag": "Urgent warning signs mentioned",
    "review_flag": "Needs staff review before booking",
    "low_confidence": "Could not route confidently",
    "no_slots": "No available slots",
    "followup_no_slots": "Follow-up: previous doctor has no slots",
    "patient_requested": "Patient asked for a receptionist",
    "other": "Other",
}


@dataclass
class HandoffView:
    """A handoff request with the details staff need to act on it.

    Attributes:
        handoff: The request.
        patient: The patient profile.
        patient_email: The patient's login email.
        intake: The related intake, if any.
        assignee_email: Email of the assigned staff member, if any.
    """

    handoff: HandoffRequest
    patient: Patient
    patient_email: str
    intake: Intake | None
    assignee_email: str | None


def create_handoff(
    db: Session,
    actor: Actor,
    *,
    patient_id: uuid.UUID,
    intake_id: uuid.UUID | None,
    reason: str,
) -> HandoffRequest:
    """Create a handoff request, reusing an open one for the same intake and reason.

    Args:
        db: Database session.
        actor: Who triggered it (the patient or the system).
        patient_id: The patient who needs help.
        intake_id: The related intake, if any.
        reason: One of the handoff reasons.

    Returns:
        The new or existing open request.
    """
    if intake_id is not None:
        existing = db.scalar(
            select(HandoffRequest).where(
                HandoffRequest.intake_id == intake_id,
                HandoffRequest.reason == reason,
                HandoffRequest.status.in_(OPEN_STATUSES),
            )
        )
        if existing is not None:
            return existing
    handoff = HandoffRequest(patient_id=patient_id, intake_id=intake_id, reason=reason)
    db.add(handoff)
    db.flush()
    AuditService.record(
        db,
        actor,
        actions.HANDOFF_CREATED,
        "handoff_request",
        handoff.id,
        metadata={"reason": reason},
    )
    return handoff


def _require_staff(actor: Actor) -> None:
    """Ensure the actor is staff or admin.

    Args:
        actor: The acting user.

    Raises:
        NotAuthorized: If the actor is not staff or admin.
    """
    if not actor.is_staff:
        raise NotAuthorized


def _view(db: Session, handoff: HandoffRequest) -> HandoffView:
    """Load the related rows of a handoff request.

    Args:
        db: Database session.
        handoff: The request.

    Returns:
        The assembled view.
    """
    patient = db.get(Patient, handoff.patient_id)
    assert patient is not None
    email = db.scalar(select(UserAccount.email).where(UserAccount.id == patient.user_id)) or ""
    assignee = (
        db.scalar(select(UserAccount.email).where(UserAccount.id == handoff.assigned_to))
        if handoff.assigned_to
        else None
    )
    intake = db.get(Intake, handoff.intake_id) if handoff.intake_id else None
    return HandoffView(handoff, patient, email, intake, assignee)


def list_handoffs(db: Session, actor: Actor, status: str | None = None) -> list[HandoffView]:
    """List handoff requests, oldest first within the chosen status group.

    Args:
        db: Database session.
        actor: The acting staff user.
        status: ``open`` (open and in progress, the default), ``resolved``, or ``all``.

    Returns:
        Up to 200 requests with their related rows.

    Raises:
        NotAuthorized: If the actor is not staff.
    """
    _require_staff(actor)
    query = select(HandoffRequest)
    if status == "resolved":
        query = query.where(HandoffRequest.status == "resolved").order_by(
            HandoffRequest.resolved_at.desc()
        )
    elif status == "all":
        query = query.order_by(HandoffRequest.created_at.desc())
    else:
        query = query.where(HandoffRequest.status.in_(OPEN_STATUSES)).order_by(
            HandoffRequest.created_at
        )
    return [_view(db, row) for row in db.scalars(query.limit(200))]


def get_handoff(
    db: Session, actor: Actor, handoff_id: uuid.UUID, *, show_wording: bool = False
) -> HandoffView:
    """Load one request for staff, auditing the patient view and any wording expansion.

    Args:
        db: Database session.
        actor: The acting staff user.
        handoff_id: The request id.
        show_wording: Whether the patient's original wording is being revealed (audited).

    Returns:
        The request view.

    Raises:
        NotAuthorized: If the actor is not staff.
        NotFound: If the request does not exist.
    """
    _require_staff(actor)
    handoff = db.get(HandoffRequest, handoff_id)
    if handoff is None:
        raise NotFound("Handoff request not found.")
    AuditService.record(db, actor, actions.PATIENT_VIEWED, "patient", handoff.patient_id)
    if show_wording and handoff.intake_id:
        AuditService.record(db, actor, actions.INTAKE_WORDING_VIEWED, "intake", handoff.intake_id)
    return _view(db, handoff)


def update_handoff(
    db: Session,
    actor: Actor,
    handoff_id: uuid.UUID,
    action: str,
    note: str = "",
    now: datetime | None = None,
) -> HandoffRequest:
    """Assign, start or resolve a handoff request.

    Args:
        db: Database session.
        actor: The acting staff user.
        handoff_id: The request id.
        action: ``assign_me``, ``start``, ``resolve`` or ``reopen``.
        note: Resolution note; required for ``resolve``.
        now: Override for the current time (tests).

    Returns:
        The updated request.

    Raises:
        NotAuthorized: If the actor is not staff.
        NotFound: If the request does not exist.
        InvalidTransition: If the action does not fit the request's status.
        PolicyViolation: If a note is missing or the action is unknown.
    """
    _require_staff(actor)
    now = now or utcnow()
    handoff = db.scalar(
        select(HandoffRequest).where(HandoffRequest.id == handoff_id).with_for_update()
    )
    if handoff is None:
        raise NotFound("Handoff request not found.")
    if action == "assign_me":
        if handoff.status == "resolved":
            raise InvalidTransition("This request is already resolved.")
        handoff.assigned_to = actor.user_id
        handoff.status = "in_progress"
    elif action == "start":
        if handoff.status != "open":
            raise InvalidTransition("This request is already being worked on.")
        handoff.status = "in_progress"
    elif action == "resolve":
        if handoff.status == "resolved":
            raise InvalidTransition("This request is already resolved.")
        if not note.strip():
            raise PolicyViolation("note_required", "Please add a note describing the outcome.")
        handoff.status = "resolved"
        handoff.resolution_note = note.strip()
        handoff.resolved_at = now
        handoff.assigned_to = handoff.assigned_to or actor.user_id
    elif action == "reopen":
        if handoff.status != "resolved":
            raise InvalidTransition("Only resolved requests can be reopened.")
        handoff.status = "open"
        handoff.resolved_at = None
    else:
        raise PolicyViolation("bad_action", "Unknown action.")
    db.flush()
    AuditService.record(
        db,
        actor,
        actions.HANDOFF_UPDATED,
        "handoff_request",
        handoff.id,
        metadata={"action": action},
    )
    return handoff

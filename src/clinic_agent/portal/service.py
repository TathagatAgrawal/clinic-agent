"""Patient-facing queries and commands. Every query is scoped to the acting patient."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import (
    InvalidTransition,
    NotAuthorized,
    NotFound,
    OfferExpired,
    PolicyViolation,
)
from clinic_agent.clock import utcnow
from clinic_agent.config import get_clinic_config
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    DoctorSpecialty,
    Notification,
    SlotOffer,
    Specialty,
)
from clinic_agent.scheduling.offers import OfferDraft, persist_offers
from clinic_agent.scheduling.policy import cutoff_message, within_patient_cutoff
from clinic_agent.scheduling.slots import SlotService
from clinic_agent.web.templating import localdt, status_label

MAX_RESCHEDULE_OFFERS = 6


@dataclass
class AppointmentGroups:
    """A patient's appointments split for display.

    Attributes:
        upcoming: Confirmed appointments that have not ended, soonest first.
        past: Completed, no-show or finished-but-unmarked appointments, newest first.
        cancelled: Cancelled appointments, newest first.
        rescheduled: Appointments that were replaced by a reschedule, newest first.
    """

    upcoming: list[Appointment] = field(default_factory=list)
    past: list[Appointment] = field(default_factory=list)
    cancelled: list[Appointment] = field(default_factory=list)
    rescheduled: list[Appointment] = field(default_factory=list)


@dataclass
class AppointmentDetail:
    """An appointment with the context needed to display it to its patient.

    Attributes:
        appointment: The appointment.
        specialties: Names of the doctor's specialties.
        parent: The earlier appointment this one follows up, if any.
        followups: Later follow-up appointments linked to this one.
        rescheduled_from: The appointment this one replaced, if any.
        rescheduled_to: The appointment that replaced this one, if any.
        can_change: Whether the patient may cancel or reschedule online now.
        change_message: Why they cannot, or the policy text when they can.
        can_followup: Whether a follow-up can be booked from this (completed) appointment.
    """

    appointment: Appointment
    specialties: list[str]
    parent: Appointment | None
    followups: list[Appointment]
    rescheduled_from: Appointment | None
    rescheduled_to: Appointment | None
    can_change: bool
    change_message: str
    can_followup: bool


@dataclass
class NoticeView:
    """A notification rendered for display.

    Attributes:
        text: Human-readable message.
        created_at: When it was created.
        appointment_id: The related appointment, if any.
        was_unread: Whether it was pending before this view.
    """

    text: str
    created_at: datetime
    appointment_id: uuid.UUID | None
    was_unread: bool


def _patient_id(actor: Actor) -> uuid.UUID:
    """Return the acting patient's id.

    Args:
        actor: The acting user.

    Returns:
        The patient profile id.

    Raises:
        NotAuthorized: If the actor is not a patient.
    """
    if not actor.is_patient or actor.patient_id is None:
        raise NotAuthorized
    return actor.patient_id


def _own_appointment(db: Session, actor: Actor, appointment_id: uuid.UUID) -> Appointment:
    """Load an appointment that belongs to the acting patient.

    Args:
        db: Database session.
        actor: The acting patient.
        appointment_id: The appointment id.

    Returns:
        The appointment with its doctor and type loaded.

    Raises:
        NotFound: If it does not exist or belongs to someone else.
    """
    appointment = db.scalar(
        select(Appointment)
        .options(joinedload(Appointment.doctor), joinedload(Appointment.appointment_type))
        .where(Appointment.id == appointment_id, Appointment.patient_id == _patient_id(actor))
    )
    if appointment is None:
        raise NotFound("Appointment not found.")
    return appointment


def list_appointments(db: Session, actor: Actor, now: datetime | None = None) -> AppointmentGroups:
    """List the acting patient's appointments grouped for display.

    Args:
        db: Database session.
        actor: The acting patient.
        now: Override for the current time (tests).

    Returns:
        The grouped appointments.
    """
    now = now or utcnow()
    rows = db.scalars(
        select(Appointment)
        .options(joinedload(Appointment.doctor), joinedload(Appointment.appointment_type))
        .where(Appointment.patient_id == _patient_id(actor))
        .order_by(Appointment.start_at)
    ).all()
    groups = AppointmentGroups()
    for row in rows:
        if row.status == "confirmed" and row.end_at >= now:
            groups.upcoming.append(row)
        elif row.status == "cancelled":
            groups.cancelled.append(row)
        elif row.status == "rescheduled":
            groups.rescheduled.append(row)
        else:
            groups.past.append(row)
    groups.past.reverse()
    groups.cancelled.reverse()
    groups.rescheduled.reverse()
    return groups


def get_appointment_detail(
    db: Session, actor: Actor, appointment_id: uuid.UUID, now: datetime | None = None
) -> AppointmentDetail:
    """Load an appointment with related appointments and the change policy state.

    Args:
        db: Database session.
        actor: The acting patient.
        appointment_id: The appointment id.
        now: Override for the current time (tests).

    Returns:
        The detail view data.

    Raises:
        NotFound: If the appointment is not the patient's.
    """
    now = now or utcnow()
    appointment = _own_appointment(db, actor, appointment_id)
    patient_id = _patient_id(actor)
    policy = get_clinic_config().booking_policy
    specialties = list(
        db.scalars(
            select(Specialty.name)
            .join(DoctorSpecialty, DoctorSpecialty.specialty_id == Specialty.id)
            .where(DoctorSpecialty.doctor_id == appointment.doctor_id)
            .order_by(DoctorSpecialty.is_primary.desc(), Specialty.name)
        )
    )

    def related(target: uuid.UUID | None) -> Appointment | None:
        """Load one of the patient's own appointments by id.

        Args:
            target: The appointment id, or None.

        Returns:
            The appointment, or None.
        """
        if target is None:
            return None
        return db.scalar(
            select(Appointment)
            .options(joinedload(Appointment.doctor))
            .where(Appointment.id == target, Appointment.patient_id == patient_id)
        )

    followups = list(
        db.scalars(
            select(Appointment)
            .options(joinedload(Appointment.doctor))
            .where(
                Appointment.parent_appointment_id == appointment.id,
                Appointment.patient_id == patient_id,
            )
            .order_by(Appointment.start_at)
        )
    )
    can_change = appointment.status == "confirmed" and appointment.end_at >= now
    message = cutoff_message(policy)
    if can_change and within_patient_cutoff(appointment.start_at, now, policy):
        can_change = False
        message = (
            f"This appointment starts within {policy.patient_change_cutoff_hours} hours, so it "
            "can no longer be changed online. Please contact the clinic."
        )
    return AppointmentDetail(
        appointment=appointment,
        specialties=specialties,
        parent=related(appointment.parent_appointment_id),
        followups=followups,
        rescheduled_from=related(appointment.rescheduled_from_id),
        rescheduled_to=related(appointment.rescheduled_to_id),
        can_change=can_change,
        change_message=message,
        can_followup=appointment.status == "completed"
        and now - appointment.start_at <= timedelta(days=policy.followup_window_days),
    )


def create_reschedule_offers(
    db: Session, actor: Actor, appointment_id: uuid.UUID, now: datetime | None = None
) -> tuple[Appointment, list[SlotOffer]]:
    """Generate and store reschedule options with the same doctor and appointment type.

    Offers are the earliest slot on each of the next days that have availability.

    Args:
        db: Database session.
        actor: The acting patient.
        appointment_id: The appointment to move.
        now: Override for the current time (tests).

    Returns:
        The appointment and its stored offers (possibly empty).

    Raises:
        NotFound: If the appointment is not the patient's.
        InvalidTransition: If it is not an upcoming confirmed appointment.
        PolicyViolation: If it is inside the patient change cutoff.
    """
    now = now or utcnow()
    config = get_clinic_config()
    appointment = _own_appointment(db, actor, appointment_id)
    if appointment.status != "confirmed" or appointment.end_at < now:
        raise InvalidTransition
    if within_patient_cutoff(appointment.start_at, now, config.booking_policy):
        raise PolicyViolation("cutoff", cutoff_message(config.booking_policy))

    slots = SlotService()
    horizon = timedelta(days=config.scheduling.horizon_days)
    found = slots.find_slots(
        db,
        [appointment.doctor_id],
        appointment.appointment_type,
        now,
        now + horizon,
        now,
        exclude_appointment_ids={appointment.id},
        patient_id=appointment.patient_id,
    )[appointment.doctor_id]
    chosen: list[OfferDraft] = []
    seen_days = set()
    tz = slots.tz
    for slot in found:
        day = slot.start_at.astimezone(tz).date()
        if slot.start_at == appointment.start_at or day in seen_days:
            continue
        seen_days.add(day)
        chosen.append(
            OfferDraft(
                doctor_id=appointment.doctor_id,
                appointment_type_id=appointment.appointment_type_id,
                start_at=slot.start_at,
                reason_text=f"Same doctor: {appointment.doctor.display_name}",
            )
        )
        if len(chosen) >= MAX_RESCHEDULE_OFFERS:
            break
    offers = persist_offers(
        db,
        patient_id=_patient_id(actor),
        drafts=chosen,
        now=now,
        ttl_minutes=config.scheduling.offer_ttl_minutes,
        rescheduling_appointment_id=appointment.id,
    )
    return appointment, offers


def get_reschedule_offer(
    db: Session,
    actor: Actor,
    appointment_id: uuid.UUID,
    offer_id: uuid.UUID,
    now: datetime | None = None,
) -> tuple[Appointment, SlotOffer]:
    """Load a stored reschedule offer for the confirmation step.

    Args:
        db: Database session.
        actor: The acting patient.
        appointment_id: The appointment being moved.
        offer_id: The chosen offer.
        now: Override for the current time (tests).

    Returns:
        The appointment and the open, unexpired offer.

    Raises:
        NotFound: If the appointment is not the patient's.
        OfferExpired: If the offer is missing, used, superseded, expired or for another
            appointment.
    """
    now = now or utcnow()
    appointment = _own_appointment(db, actor, appointment_id)
    offer = db.scalar(
        select(SlotOffer).where(
            SlotOffer.id == offer_id,
            SlotOffer.patient_id == _patient_id(actor),
            SlotOffer.rescheduling_appointment_id == appointment.id,
        )
    )
    if offer is None or offer.status != "open" or offer.expires_at <= now:
        raise OfferExpired
    return appointment, offer


def appointment_type_for(db: Session, appointment: Appointment) -> AppointmentType:
    """Return the appointment's type.

    Args:
        db: Database session.
        appointment: The appointment.

    Returns:
        Its appointment type.
    """
    appointment_type = db.get(AppointmentType, appointment.appointment_type_id)
    assert appointment_type is not None
    return appointment_type


def describe_notice(notification: Notification) -> str:
    """Turn a notification row into a sentence for the patient.

    Args:
        notification: The notification.

    Returns:
        A human-readable message with clinic-local times.
    """
    payload = notification.payload
    doctor = payload.get("doctor", "your doctor")
    when = localdt(datetime.fromisoformat(payload["start_at"])) if payload.get("start_at") else ""
    kind = notification.kind
    if kind == "booked":
        return f"Your appointment with {doctor} on {when} is confirmed."
    if kind == "cancelled":
        return f"Your appointment with {doctor} on {when} was cancelled."
    if kind == "rescheduled":
        return f"Your appointment with {doctor} was moved to {when}."
    label = status_label(payload.get("status", ""))
    return f"Your appointment with {doctor} on {when} was marked {label}."


def list_notices(db: Session, actor: Actor, now: datetime | None = None) -> list[NoticeView]:
    """List the patient's notices, newest first, and mark pending ones delivered.

    Args:
        db: Database session.
        actor: The acting patient.
        now: Override for the current time (tests).

    Returns:
        The rendered notices.
    """
    now = now or utcnow()
    rows = db.scalars(
        select(Notification)
        .where(Notification.patient_id == _patient_id(actor))
        .order_by(Notification.created_at.desc())
        .limit(100)
    ).all()
    views = []
    for row in rows:
        views.append(
            NoticeView(
                text=describe_notice(row),
                created_at=row.created_at,
                appointment_id=row.appointment_id,
                was_unread=row.status == "pending",
            )
        )
        if row.status == "pending":
            row.status = "delivered"
            row.delivered_at = now
    return views

"""Booking service: the only writer of appointments.

Every operation runs inside the caller's transaction: it locks the relevant doctor row, validates
policy and availability, writes the change, and records the audit event and notification outbox
row together, so a failure leaves nothing half-done.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import (
    ConcurrentModification,
    IdempotencyConflict,
    InvalidTransition,
    NotAuthorized,
    NotFound,
    OfferExpired,
    PatientOverlap,
    PolicyViolation,
    SlotUnavailable,
)
from clinic_agent.clock import utcnow
from clinic_agent.config import BookingPolicy, get_clinic_config
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    Doctor,
    Intake,
    SlotOffer,
)
from clinic_agent.db.retry import retry_transaction
from clinic_agent.notifications import outbox
from clinic_agent.scheduling.policy import cutoff_message, within_patient_cutoff
from clinic_agent.scheduling.slots import SlotService

TERMINAL_TARGETS = ("completed", "no_show")


class _IdempotencyRace(Exception):
    """Internal: a concurrent request inserted the same idempotency key first."""


def _constraint_name(error: IntegrityError) -> str | None:
    """Extract the violated constraint name from a database integrity error.

    Args:
        error: The SQLAlchemy integrity error.

    Returns:
        The PostgreSQL constraint name, if the driver reports one.
    """
    diag = getattr(error.orig, "diag", None)
    return getattr(diag, "constraint_name", None)


def _raise_for_integrity(error: IntegrityError) -> None:
    """Translate a database integrity error into a typed booking error.

    Args:
        error: The SQLAlchemy integrity error.

    Raises:
        SlotUnavailable: For a doctor overlap.
        PatientOverlap: For a patient overlap.
        _IdempotencyRace: For a duplicate idempotency key.
        IntegrityError: Re-raised if it is not one of the known constraints.
    """
    name = _constraint_name(error)
    if name == "no_doctor_overlap":
        raise SlotUnavailable from error
    if name == "no_patient_overlap":
        raise PatientOverlap from error
    if name == "uq_appointment_idempotency_key":
        raise _IdempotencyRace from error
    raise error


class BookingService:
    """Creates, cancels, reschedules and updates appointments."""

    def __init__(
        self, slots: SlotService | None = None, policy: BookingPolicy | None = None
    ) -> None:
        """Create the service.

        Args:
            slots: Slot service used for revalidation; defaults to the configured one.
            policy: Booking policy; defaults to the configured one.
        """
        self.slots = slots or SlotService()
        self.policy = policy or get_clinic_config().booking_policy

    # -- helpers -------------------------------------------------------------------------

    def _existing_by_key(self, db: Session, key: str) -> Appointment | None:
        """Look up an appointment by idempotency key.

        Args:
            db: Database session.
            key: The idempotency key.

        Returns:
            The appointment, if one exists.
        """
        return db.scalar(select(Appointment).where(Appointment.idempotency_key == key))

    def _lock_doctors(self, db: Session, doctor_ids: list[uuid.UUID]) -> dict[uuid.UUID, Doctor]:
        """Lock doctor rows in a stable order to serialize bookings and avoid deadlocks.

        Args:
            db: Database session.
            doctor_ids: Doctors to lock.

        Returns:
            The locked doctors by id.

        Raises:
            NotFound: If a doctor does not exist.
        """
        ordered = sorted(set(doctor_ids))
        rows = db.scalars(
            select(Doctor).where(Doctor.id.in_(ordered)).order_by(Doctor.id).with_for_update()
        ).all()
        found = {doctor.id: doctor for doctor in rows}
        if len(found) != len(ordered):
            raise NotFound("Doctor not found.")
        return found

    def _load_appointment(
        self, db: Session, actor: Actor, appointment_id: uuid.UUID
    ) -> Appointment:
        """Load and lock an appointment the actor may act on.

        Args:
            db: Database session.
            actor: Who is asking.
            appointment_id: The appointment id.

        Returns:
            The locked appointment.

        Raises:
            NotFound: If it does not exist or belongs to another patient.
            NotAuthorized: If the actor is neither a patient nor staff.
        """
        if not (actor.is_patient or actor.is_staff):
            raise NotAuthorized
        appointment = db.scalar(
            select(Appointment).where(Appointment.id == appointment_id).with_for_update()
        )
        if appointment is None or (actor.is_patient and appointment.patient_id != actor.patient_id):
            raise NotFound("Appointment not found.")
        return appointment

    def _check_change_allowed(
        self, actor: Actor, appointment: Appointment, now: datetime, reason: str | None
    ) -> bool:
        """Apply the cancel/reschedule policy for the actor.

        Args:
            actor: Who is changing the appointment.
            appointment: The appointment being changed.
            now: The current instant.
            reason: Reason supplied by staff, if any.

        Returns:
            True if a staff override of the patient cutoff is being used.

        Raises:
            PolicyViolation: If a patient is inside the cutoff, or staff override without a reason.
        """
        inside_cutoff = within_patient_cutoff(appointment.start_at, now, self.policy)
        if actor.is_patient:
            if inside_cutoff:
                raise PolicyViolation("cutoff", cutoff_message(self.policy))
            return False
        if inside_cutoff:
            if not (reason and reason.strip()):
                raise PolicyViolation(
                    "reason_required",
                    "A reason is required for changes inside the patient cutoff window.",
                )
            return True
        return False

    def _build(
        self,
        actor: Actor,
        *,
        patient_id: uuid.UUID,
        doctor_id: uuid.UUID,
        appointment_type: AppointmentType,
        start_at: datetime,
        idempotency_key: str,
        parent_appointment_id: uuid.UUID | None = None,
        intake_id: uuid.UUID | None = None,
        rescheduled_from_id: uuid.UUID | None = None,
    ) -> Appointment:
        """Construct (but do not persist) an appointment row.

        Args:
            actor: Who is booking.
            patient_id: The patient.
            doctor_id: The doctor.
            appointment_type: Type providing duration and buffer.
            start_at: Visit start (UTC).
            idempotency_key: Key making the request safe to retry.
            parent_appointment_id: Parent appointment for follow-ups.
            intake_id: The intake this booking resolves.
            rescheduled_from_id: Predecessor when this is a reschedule.

        Returns:
            A new :class:`Appointment` with an explicit id.

        Raises:
            NotAuthorized: If the actor has no user id to attribute the booking to.
        """
        if actor.user_id is None:
            raise NotAuthorized
        end_at = start_at + timedelta(minutes=appointment_type.duration_minutes)
        return Appointment(
            id=uuid.uuid4(),
            patient_id=patient_id,
            doctor_id=doctor_id,
            appointment_type_id=appointment_type.id,
            start_at=start_at,
            end_at=end_at,
            blocked_until=end_at + timedelta(minutes=appointment_type.buffer_minutes),
            status="confirmed",
            parent_appointment_id=parent_appointment_id,
            rescheduled_from_id=rescheduled_from_id,
            intake_id=intake_id,
            idempotency_key=idempotency_key,
            booked_by=actor.user_id,
        )

    def validate_followup_parent(
        self, db: Session, parent_id: uuid.UUID, patient_id: uuid.UUID, now: datetime
    ) -> Appointment:
        """Check that a follow-up's parent is valid.

        Args:
            db: Database session.
            parent_id: The proposed parent appointment.
            patient_id: The patient booking the follow-up.
            now: The current instant.

        Returns:
            The parent appointment.

        Raises:
            PolicyViolation: If the parent is missing, belongs to someone else, is not completed
                or is outside the follow-up window.
        """
        parent = db.get(Appointment, parent_id)
        window = timedelta(days=self.policy.followup_window_days)
        if (
            parent is None
            or parent.patient_id != patient_id
            or parent.status != "completed"
            or now - parent.start_at > window
        ):
            raise PolicyViolation(
                "invalid_parent",
                "A follow-up needs a completed earlier visit within the last "
                f"{self.policy.followup_window_days} days.",
            )
        return parent

    def _consume_offer(
        self, db: Session, offer_id: uuid.UUID, patient_id: uuid.UUID, now: datetime
    ) -> SlotOffer:
        """Lock a slot offer and check it is still usable.

        Args:
            db: Database session.
            offer_id: The offer id.
            patient_id: The patient who must own the offer.
            now: The current instant.

        Returns:
            The locked, open offer.

        Raises:
            OfferExpired: If the offer is missing, not the patient's, used, superseded or expired.
        """
        offer = db.scalar(select(SlotOffer).where(SlotOffer.id == offer_id).with_for_update())
        if (
            offer is None
            or offer.patient_id != patient_id
            or offer.status != "open"
            or offer.expires_at <= now
        ):
            raise OfferExpired
        return offer

    def _notify(
        self,
        db: Session,
        kind: str,
        appointment: Appointment,
        doctor: Doctor,
        **extra: Any,
    ) -> None:
        """Enqueue the patient notification for an appointment change.

        Args:
            db: Database session.
            kind: Notification kind.
            appointment: The affected appointment.
            doctor: The appointment's doctor (for display data).
            **extra: Additional payload entries.
        """
        outbox.enqueue(
            db,
            patient_id=appointment.patient_id,
            kind=kind,
            appointment_id=appointment.id,
            payload={
                "doctor": doctor.display_name,
                "start_at": appointment.start_at.isoformat(),
                "end_at": appointment.end_at.isoformat(),
                **extra,
            },
        )

    # -- operations ----------------------------------------------------------------------

    @retry_transaction()
    def book(
        self,
        db: Session,
        actor: Actor,
        *,
        patient_id: uuid.UUID,
        doctor_id: uuid.UUID,
        appointment_type_id: uuid.UUID,
        start_at: datetime,
        idempotency_key: str,
        parent_appointment_id: uuid.UUID | None = None,
        intake_id: uuid.UUID | None = None,
        offer_id: uuid.UUID | None = None,
        override_reason: str | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Book an appointment, or return the existing one for a repeated idempotency key.

        Args:
            db: Database session (the caller commits).
            actor: Who is booking; patients may only book for themselves.
            patient_id: The patient the appointment is for.
            doctor_id: The doctor.
            appointment_type_id: The appointment type.
            start_at: Visit start (UTC).
            idempotency_key: Key making the request safe to retry.
            parent_appointment_id: Parent appointment for follow-ups.
            intake_id: The intake this booking resolves.
            offer_id: The slot offer being accepted, if any.
            override_reason: Staff reason for booking inside the minimum lead time.
            now: Override for the current time (tests).

        Returns:
            The confirmed appointment.

        Raises:
            NotAuthorized: If a patient books for someone else or the role cannot book.
            NotFound: If the doctor or appointment type does not exist.
            SlotUnavailable: If the slot is no longer bookable.
            PatientOverlap: If the patient has an overlapping appointment.
            PolicyViolation: If a booking policy rule is broken.
            OfferExpired: If the offer is no longer usable.
            IdempotencyConflict: If the key was used for a different request.
        """
        now = now or utcnow()
        existing = self._existing_by_key(db, idempotency_key)
        if existing is not None:
            return self._replay(existing, patient_id, doctor_id, start_at)
        if actor.is_patient:
            if actor.patient_id != patient_id:
                raise NotAuthorized
        elif not actor.is_staff:
            raise NotAuthorized

        doctor = self._lock_doctors(db, [doctor_id])[doctor_id]
        # A concurrent request with the same key may have committed while we waited for the lock.
        existing = self._existing_by_key(db, idempotency_key)
        if existing is not None:
            return self._replay(existing, patient_id, doctor_id, start_at)
        if not doctor.is_active:
            raise SlotUnavailable("This doctor is not available for booking.")
        appointment_type = db.get(AppointmentType, appointment_type_id)
        if appointment_type is None:
            raise NotFound("Appointment type not found.")

        offer = None
        if offer_id is not None:
            offer = self._consume_offer(db, offer_id, patient_id, now)
            if offer.doctor_id != doctor_id or offer.start_at != start_at:
                raise OfferExpired

        lead_override = actor.is_staff and bool(override_reason and override_reason.strip())
        if start_at <= now or not self.slots.is_bookable(
            db, doctor_id, appointment_type, start_at, now, enforce_lead=not lead_override
        ):
            raise SlotUnavailable

        if actor.is_patient:
            active = db.scalar(
                select(func.count())
                .select_from(Appointment)
                .where(
                    Appointment.patient_id == patient_id,
                    Appointment.status == "confirmed",
                    Appointment.start_at > now,
                )
            )
            if (active or 0) >= self.policy.max_active_future_appointments:
                raise PolicyViolation(
                    "too_many_appointments",
                    f"You can have at most {self.policy.max_active_future_appointments} "
                    "upcoming appointments. Please cancel one or contact the clinic.",
                )
        if parent_appointment_id is not None:
            self.validate_followup_parent(db, parent_appointment_id, patient_id, now)

        appointment = self._build(
            actor,
            patient_id=patient_id,
            doctor_id=doctor_id,
            appointment_type=appointment_type,
            start_at=start_at,
            idempotency_key=idempotency_key,
            parent_appointment_id=parent_appointment_id,
            intake_id=intake_id,
        )
        try:
            with db.begin_nested():
                db.add(appointment)
                db.flush()
        except IntegrityError as error:
            try:
                _raise_for_integrity(error)
            except _IdempotencyRace:
                raced = self._existing_by_key(db, idempotency_key)
                if raced is None:
                    raise
                return self._replay(raced, patient_id, doctor_id, start_at)

        if offer is not None:
            offer.status = "booked"
            offer.appointment_id = appointment.id
        if intake_id is not None:
            intake = db.get(Intake, intake_id)
            if intake is not None and intake.patient_id == patient_id:
                intake.status = "booked"
        AuditService.record(
            db,
            actor,
            actions.APPOINTMENT_BOOKED,
            "appointment",
            appointment.id,
            metadata={
                "doctor_id": str(doctor_id),
                "appointment_type": appointment_type.code,
                "start_at": start_at.isoformat(),
                "followup": parent_appointment_id is not None,
            },
        )
        if lead_override:
            AuditService.record(
                db,
                actor,
                actions.APPOINTMENT_OVERRIDE,
                "appointment",
                appointment.id,
                reason=override_reason,
            )
        self._notify(db, "booked", appointment, doctor)
        return appointment

    def _replay(
        self,
        existing: Appointment,
        patient_id: uuid.UUID,
        doctor_id: uuid.UUID,
        start_at: datetime,
    ) -> Appointment:
        """Return an earlier result for a repeated idempotency key after checking it matches.

        Args:
            existing: The appointment created by the earlier request.
            patient_id: Patient of the repeated request.
            doctor_id: Doctor of the repeated request.
            start_at: Start of the repeated request.

        Returns:
            The existing appointment.

        Raises:
            IdempotencyConflict: If the repeated request differs from the original.
        """
        if (
            existing.patient_id != patient_id
            or existing.doctor_id != doctor_id
            or existing.start_at != start_at
        ):
            raise IdempotencyConflict
        return existing

    @retry_transaction()
    def cancel(
        self,
        db: Session,
        actor: Actor,
        appointment_id: uuid.UUID,
        *,
        reason: str | None = None,
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Cancel a confirmed appointment.

        Args:
            db: Database session (the caller commits).
            actor: Who is cancelling.
            appointment_id: The appointment.
            reason: Reason; required for staff inside the patient cutoff window.
            expected_version: If given, the version the caller loaded (optimistic concurrency).
            now: Override for the current time (tests).

        Returns:
            The cancelled appointment.

        Raises:
            NotFound: If the appointment does not exist or is not the patient's.
            InvalidTransition: If it is not confirmed.
            PolicyViolation: If the patient is inside the cutoff or staff give no reason.
            ConcurrentModification: If ``expected_version`` is stale.
        """
        now = now or utcnow()
        appointment = self._load_appointment(db, actor, appointment_id)
        if expected_version is not None and appointment.version != expected_version:
            raise ConcurrentModification
        if appointment.status != "confirmed":
            raise InvalidTransition
        override = self._check_change_allowed(actor, appointment, now, reason)
        appointment.status = "cancelled"
        appointment.cancelled_at = now
        appointment.cancelled_by = actor.user_id
        appointment.status_reason = (reason or "").strip() or None
        appointment.version += 1
        db.flush()
        doctor = db.get(Doctor, appointment.doctor_id)
        assert doctor is not None
        AuditService.record(
            db,
            actor,
            actions.APPOINTMENT_CANCELLED,
            "appointment",
            appointment.id,
            reason=appointment.status_reason,
        )
        if override:
            AuditService.record(
                db,
                actor,
                actions.APPOINTMENT_OVERRIDE,
                "appointment",
                appointment.id,
                reason=reason,
            )
        self._notify(db, "cancelled", appointment, doctor)
        return appointment

    @retry_transaction()
    def reschedule(
        self,
        db: Session,
        actor: Actor,
        appointment_id: uuid.UUID,
        *,
        new_doctor_id: uuid.UUID,
        new_start_at: datetime,
        idempotency_key: str,
        reason: str | None = None,
        offer_id: uuid.UUID | None = None,
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Move an appointment to a new slot atomically.

        The new slot is validated first (ignoring the appointment being moved). The old row is
        then released and the new row inserted inside a savepoint, so any failure leaves the
        original appointment untouched.

        Args:
            db: Database session (the caller commits).
            actor: Who is rescheduling.
            appointment_id: The appointment to move.
            new_doctor_id: The doctor for the new slot.
            new_start_at: The new start (UTC).
            idempotency_key: Key making the request safe to retry.
            reason: Reason; required for staff inside the patient cutoff window.
            offer_id: The slot offer being accepted, if any.
            expected_version: If given, the version the caller loaded (optimistic concurrency).
            now: Override for the current time (tests).

        Returns:
            The new confirmed appointment.

        Raises:
            NotFound: If the appointment or doctor does not exist or is not the patient's.
            InvalidTransition: If the appointment is not confirmed.
            PolicyViolation: If the cutoff policy blocks the change.
            SlotUnavailable: If the new slot is not bookable.
            PatientOverlap: If the patient has another overlapping appointment.
            OfferExpired: If the offer is no longer usable.
            ConcurrentModification: If ``expected_version`` is stale.
            IdempotencyConflict: If the key was used for a different request.
        """
        now = now or utcnow()
        existing = self._existing_by_key(db, idempotency_key)
        if existing is not None:
            return self._replay(existing, existing.patient_id, new_doctor_id, new_start_at)

        old = self._load_appointment(db, actor, appointment_id)
        if expected_version is not None and old.version != expected_version:
            raise ConcurrentModification
        if old.status != "confirmed":
            raise InvalidTransition
        override = self._check_change_allowed(actor, old, now, reason)

        doctors = self._lock_doctors(db, [old.doctor_id, new_doctor_id])
        existing = self._existing_by_key(db, idempotency_key)
        if existing is not None:
            return self._replay(existing, existing.patient_id, new_doctor_id, new_start_at)
        new_doctor = doctors[new_doctor_id]
        if not new_doctor.is_active:
            raise SlotUnavailable("This doctor is not available for booking.")
        appointment_type = db.get(AppointmentType, old.appointment_type_id)
        assert appointment_type is not None

        offer = None
        if offer_id is not None:
            offer = self._consume_offer(db, offer_id, old.patient_id, now)
            if offer.doctor_id != new_doctor_id or offer.start_at != new_start_at:
                raise OfferExpired

        if new_start_at <= now or not self.slots.is_bookable(
            db,
            new_doctor_id,
            appointment_type,
            new_start_at,
            now,
            enforce_lead=not (actor.is_staff and override),
            exclude_appointment_ids={old.id},
        ):
            raise SlotUnavailable

        new = self._build(
            actor,
            patient_id=old.patient_id,
            doctor_id=new_doctor_id,
            appointment_type=appointment_type,
            start_at=new_start_at,
            idempotency_key=idempotency_key,
            parent_appointment_id=old.parent_appointment_id,
            intake_id=old.intake_id,
            rescheduled_from_id=old.id,
        )
        try:
            with db.begin_nested():
                old.status = "rescheduled"
                old.version += 1
                db.flush()
                db.add(new)
                db.flush()
                old.rescheduled_to_id = new.id
                db.flush()
        except IntegrityError as error:
            _raise_for_integrity(error)

        if offer is not None:
            offer.status = "booked"
            offer.appointment_id = new.id
        AuditService.record(
            db,
            actor,
            actions.APPOINTMENT_RESCHEDULED,
            "appointment",
            new.id,
            reason=(reason or "").strip() or None,
            metadata={"from_appointment_id": str(old.id), "doctor_id": str(new_doctor_id)},
        )
        if override:
            AuditService.record(
                db, actor, actions.APPOINTMENT_OVERRIDE, "appointment", new.id, reason=reason
            )
        self._notify(db, "rescheduled", new, new_doctor, previous_start_at=old.start_at.isoformat())
        return new

    @retry_transaction()
    def set_status(
        self,
        db: Session,
        actor: Actor,
        appointment_id: uuid.UUID,
        new_status: str,
        *,
        reason: str | None = None,
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Mark a confirmed appointment completed or no-show (staff only).

        Args:
            db: Database session (the caller commits).
            actor: Must be staff or admin.
            appointment_id: The appointment.
            new_status: ``completed`` or ``no_show``.
            reason: Optional note.
            expected_version: If given, the version the caller loaded (optimistic concurrency).
            now: Override for the current time (tests).

        Returns:
            The updated appointment.

        Raises:
            NotAuthorized: If the actor is not staff.
            NotFound: If the appointment does not exist.
            InvalidTransition: If it is not confirmed or the target is not allowed.
            PolicyViolation: If the appointment has not started yet.
            ConcurrentModification: If ``expected_version`` is stale.
        """
        now = now or utcnow()
        if not actor.is_staff:
            raise NotAuthorized
        if new_status not in TERMINAL_TARGETS:
            raise InvalidTransition("Status must be 'completed' or 'no_show'.")
        appointment = self._load_appointment(db, actor, appointment_id)
        if expected_version is not None and appointment.version != expected_version:
            raise ConcurrentModification
        if appointment.status != "confirmed":
            raise InvalidTransition
        if now < appointment.start_at:
            raise PolicyViolation("too_early", "This appointment has not started yet.")
        appointment.status = new_status
        appointment.status_reason = (reason or "").strip() or None
        appointment.version += 1
        db.flush()
        doctor = db.get(Doctor, appointment.doctor_id)
        assert doctor is not None
        AuditService.record(
            db,
            actor,
            actions.APPOINTMENT_STATUS_CHANGED,
            "appointment",
            appointment.id,
            reason=appointment.status_reason,
            metadata={"status": new_status},
        )
        self._notify(db, "status_changed", appointment, doctor, status=new_status)
        return appointment

    @retry_transaction()
    def check_in(
        self, db: Session, actor: Actor, appointment_id: uuid.UUID, *, now: datetime | None = None
    ) -> Appointment:
        """Record that the patient has arrived (staff only).

        Args:
            db: Database session (the caller commits).
            actor: Must be staff or admin.
            appointment_id: The appointment.
            now: Override for the current time (tests).

        Returns:
            The updated appointment.

        Raises:
            NotAuthorized: If the actor is not staff.
            NotFound: If the appointment does not exist.
            InvalidTransition: If it is not confirmed.
        """
        now = now or utcnow()
        if not actor.is_staff:
            raise NotAuthorized
        appointment = self._load_appointment(db, actor, appointment_id)
        if appointment.status != "confirmed":
            raise InvalidTransition
        appointment.checked_in_at = now
        appointment.version += 1
        db.flush()
        AuditService.record(
            db,
            actor,
            actions.APPOINTMENT_STATUS_CHANGED,
            "appointment",
            appointment.id,
            metadata={"checked_in": True},
        )
        return appointment

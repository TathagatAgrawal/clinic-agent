"""Staff queries and views. Staff see operational detail, so sensitive reads are audited."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import NotAuthorized, NotFound
from clinic_agent.clock import age_years, clinic_tz, utcnow
from clinic_agent.config import get_clinic_config
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    AuditEvent,
    Doctor,
    DoctorSpecialty,
    HandoffRequest,
    Intake,
    Patient,
    Specialty,
    UserAccount,
)
from clinic_agent.scheduling.slots import Slot, SlotService

STATUSES = ("confirmed", "completed", "no_show", "cancelled", "rescheduled")


@dataclass
class ScheduleFilters:
    """Filters of the staff schedule view.

    Attributes:
        start: First clinic-local day (inclusive).
        end: Last clinic-local day (inclusive).
        doctor_id: Only this doctor's appointments.
        status: Only this status.
        specialty_id: Only appointments with doctors in this specialty.
        followup: True for follow-ups only, False for non-follow-ups only, None for all.
    """

    start: date
    end: date
    doctor_id: uuid.UUID | None = None
    status: str | None = None
    specialty_id: uuid.UUID | None = None
    followup: bool | None = None


@dataclass
class DashboardData:
    """Numbers and lists shown on the staff dashboard.

    Attributes:
        today: Today's clinic-local date.
        today_appointments: Today's appointments in time order.
        status_counts: Today's appointment count per status.
        upcoming_7_days: Confirmed appointments starting in the next seven days.
        open_handoffs: Handoff requests that are open or in progress.
    """

    today: date
    today_appointments: list[Appointment]
    status_counts: dict[str, int]
    upcoming_7_days: int
    open_handoffs: int


@dataclass
class StaffAppointmentDetail:
    """An appointment with everything staff may see about it.

    Attributes:
        appointment: The appointment.
        patient: The patient profile.
        patient_email: The patient's login email.
        specialties: Names of the doctor's specialties.
        intake: The linked intake, if any.
        parent: The appointment this one follows up, if any.
        followups: Linked follow-up appointments.
        rescheduled_from: The appointment this one replaced, if any.
        rescheduled_to: The appointment that replaced this one, if any.
        audit_events: Audit history for the appointment, newest first.
    """

    appointment: Appointment
    patient: Patient
    patient_email: str
    specialties: list[str]
    intake: Intake | None
    parent: Appointment | None
    followups: list[Appointment]
    rescheduled_from: Appointment | None
    rescheduled_to: Appointment | None
    audit_events: list[AuditEvent]


def _require_staff(actor: Actor) -> None:
    """Ensure the actor is staff or admin.

    Args:
        actor: The acting user.

    Raises:
        NotAuthorized: If the actor is not staff or admin.
    """
    if not actor.is_staff:
        raise NotAuthorized


def day_range_utc(start: date, end: date) -> tuple[datetime, datetime]:
    """Convert inclusive clinic-local days to a half-open UTC range.

    Args:
        start: First local day.
        end: Last local day (inclusive).

    Returns:
        ``(start_utc, end_utc)`` covering the whole days.
    """
    tz = clinic_tz()
    lo = datetime.combine(start, time.min, tzinfo=tz).astimezone(UTC)
    hi = datetime.combine(end + timedelta(days=1), time.min, tzinfo=tz).astimezone(UTC)
    return lo, hi


def today_local(now: datetime | None = None) -> date:
    """Return the current clinic-local date.

    Args:
        now: Override for the current instant (tests).

    Returns:
        Today's date in the clinic time zone.
    """
    return (now or utcnow()).astimezone(clinic_tz()).date()


def query_schedule(db: Session, actor: Actor, filters: ScheduleFilters) -> list[Appointment]:
    """List appointments matching the filters, in time order.

    Args:
        db: Database session.
        actor: The acting staff user.
        filters: The schedule filters.

    Returns:
        Up to 500 appointments with patient, doctor and type loaded.

    Raises:
        NotAuthorized: If the actor is not staff.
    """
    _require_staff(actor)
    lo, hi = day_range_utc(filters.start, filters.end)
    query = (
        select(Appointment)
        .options(
            joinedload(Appointment.patient),
            joinedload(Appointment.doctor),
            joinedload(Appointment.appointment_type),
        )
        .where(Appointment.start_at >= lo, Appointment.start_at < hi)
    )
    if filters.doctor_id:
        query = query.where(Appointment.doctor_id == filters.doctor_id)
    if filters.status:
        query = query.where(Appointment.status == filters.status)
    if filters.specialty_id:
        query = query.where(
            Appointment.doctor_id.in_(
                select(DoctorSpecialty.doctor_id).where(
                    DoctorSpecialty.specialty_id == filters.specialty_id
                )
            )
        )
    if filters.followup is True:
        query = query.where(Appointment.parent_appointment_id.is_not(None))
    elif filters.followup is False:
        query = query.where(Appointment.parent_appointment_id.is_(None))
    return list(db.scalars(query.order_by(Appointment.start_at).limit(500)).unique())


def dashboard(db: Session, actor: Actor, now: datetime | None = None) -> DashboardData:
    """Collect the staff dashboard numbers and today's appointments.

    Args:
        db: Database session.
        actor: The acting staff user.
        now: Override for the current instant (tests).

    Returns:
        The dashboard data.

    Raises:
        NotAuthorized: If the actor is not staff.
    """
    _require_staff(actor)
    now = now or utcnow()
    today = today_local(now)
    todays = query_schedule(db, actor, ScheduleFilters(start=today, end=today))
    counts: dict[str, int] = dict.fromkeys(STATUSES, 0)
    for appointment in todays:
        counts[appointment.status] = counts.get(appointment.status, 0) + 1
    upcoming = db.scalar(
        select(func.count())
        .select_from(Appointment)
        .where(
            Appointment.status == "confirmed",
            Appointment.start_at >= now,
            Appointment.start_at < now + timedelta(days=7),
        )
    )
    open_handoffs = db.scalar(
        select(func.count())
        .select_from(HandoffRequest)
        .where(HandoffRequest.status.in_(("open", "in_progress")))
    )
    return DashboardData(
        today=today,
        today_appointments=todays,
        status_counts=counts,
        upcoming_7_days=upcoming or 0,
        open_handoffs=open_handoffs or 0,
    )


def get_appointment_detail(
    db: Session, actor: Actor, appointment_id: uuid.UUID
) -> StaffAppointmentDetail:
    """Load an appointment for staff and record that patient details were viewed.

    Args:
        db: Database session.
        actor: The acting staff user.
        appointment_id: The appointment id.

    Returns:
        The detail view data.

    Raises:
        NotAuthorized: If the actor is not staff.
        NotFound: If the appointment does not exist.
    """
    _require_staff(actor)
    appointment = db.scalar(
        select(Appointment)
        .options(joinedload(Appointment.doctor), joinedload(Appointment.appointment_type))
        .where(Appointment.id == appointment_id)
    )
    if appointment is None:
        raise NotFound("Appointment not found.")
    patient = db.get(Patient, appointment.patient_id)
    assert patient is not None
    email = db.scalar(select(UserAccount.email).where(UserAccount.id == patient.user_id)) or ""
    AuditService.record(
        db,
        actor,
        actions.PATIENT_VIEWED,
        "patient",
        patient.id,
        metadata={"appointment_id": str(appointment.id)},
    )

    def related(target: uuid.UUID | None) -> Appointment | None:
        """Load a related appointment by id.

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
            .where(Appointment.id == target)
        )

    specialties = list(
        db.scalars(
            select(Specialty.name)
            .join(DoctorSpecialty, DoctorSpecialty.specialty_id == Specialty.id)
            .where(DoctorSpecialty.doctor_id == appointment.doctor_id)
            .order_by(DoctorSpecialty.is_primary.desc(), Specialty.name)
        )
    )
    followups = list(
        db.scalars(
            select(Appointment)
            .options(joinedload(Appointment.doctor))
            .where(Appointment.parent_appointment_id == appointment.id)
            .order_by(Appointment.start_at)
        )
    )
    events = list(
        db.scalars(
            select(AuditEvent)
            .where(AuditEvent.entity_type == "appointment", AuditEvent.entity_id == appointment.id)
            .order_by(AuditEvent.occurred_at.desc(), AuditEvent.id.desc())
        )
    )
    return StaffAppointmentDetail(
        appointment=appointment,
        patient=patient,
        patient_email=email,
        specialties=specialties,
        intake=db.get(Intake, appointment.intake_id) if appointment.intake_id else None,
        parent=related(appointment.parent_appointment_id),
        followups=followups,
        rescheduled_from=related(appointment.rescheduled_from_id),
        rescheduled_to=related(appointment.rescheduled_to_id),
        audit_events=events,
    )


def search_patients(db: Session, actor: Actor, query: str) -> list[tuple[Patient, str]]:
    """Search patients by name, phone or email.

    The search is audited with the number of results only, never the query text.

    Args:
        db: Database session.
        actor: The acting staff user.
        query: Text to look for (at least two characters).

    Returns:
        Up to 25 ``(patient, email)`` pairs ordered by name.

    Raises:
        NotAuthorized: If the actor is not staff.
    """
    _require_staff(actor)
    query = query.strip()
    if len(query) < 2:
        return []
    pattern = f"%{query}%"
    rows = db.execute(
        select(Patient, UserAccount.email)
        .join(UserAccount, UserAccount.id == Patient.user_id)
        .where(
            or_(
                Patient.full_name.ilike(pattern),
                Patient.phone.ilike(pattern),
                UserAccount.email.ilike(pattern),
            )
        )
        .order_by(Patient.full_name)
        .limit(25)
    ).all()
    AuditService.record(
        db, actor, actions.PATIENT_SEARCHED, "patient", metadata={"result_count": len(rows)}
    )
    return [(patient, email) for patient, email in rows]


def get_patient(db: Session, actor: Actor, patient_id: uuid.UUID) -> tuple[Patient, str]:
    """Load a patient and email for staff.

    Args:
        db: Database session.
        actor: The acting staff user.
        patient_id: The patient id.

    Returns:
        The patient and their email.

    Raises:
        NotAuthorized: If the actor is not staff.
        NotFound: If the patient does not exist.
    """
    _require_staff(actor)
    row = db.execute(
        select(Patient, UserAccount.email)
        .join(UserAccount, UserAccount.id == Patient.user_id)
        .where(Patient.id == patient_id)
    ).first()
    if row is None:
        raise NotFound("Patient not found.")
    return row[0], row[1]


@dataclass
class PatientOverview:
    """Everything the staff patient page shows.

    Attributes:
        patient: The patient profile.
        email: The patient's login email.
        age: Age in whole years today.
        upcoming: Confirmed appointments that have not ended, soonest first.
        past: Completed, no-show and finished confirmed appointments, newest first.
        other: Cancelled and rescheduled appointments, newest first.
        completed: Number of completed visits.
        no_shows: Number of no-shows.
        cancelled: Number of cancelled appointments.
        open_handoffs: Handoff requests still open or in progress.
    """

    patient: Patient
    email: str
    age: int
    upcoming: list[Appointment]
    past: list[Appointment]
    other: list[Appointment]
    completed: int
    no_shows: int
    cancelled: int
    open_handoffs: list[HandoffRequest]


def patient_overview(
    db: Session, actor: Actor, patient_id: uuid.UUID, now: datetime | None = None
) -> PatientOverview:
    """Load a patient's basic details and appointment history for staff.

    Viewing is audited. Symptom text is not shown here; staff open it from a handoff or an
    appointment, where that access is audited separately.

    Args:
        db: Database session.
        actor: The acting staff user.
        patient_id: The patient id.
        now: Override for the current time (tests).

    Returns:
        The assembled overview.

    Raises:
        NotAuthorized: If the actor is not staff.
        NotFound: If the patient does not exist.
    """
    patient, email = get_patient(db, actor, patient_id)
    now = now or utcnow()
    rows = db.scalars(
        select(Appointment)
        .options(joinedload(Appointment.doctor), joinedload(Appointment.appointment_type))
        .where(Appointment.patient_id == patient_id)
        .order_by(Appointment.start_at)
    ).all()
    upcoming = [a for a in rows if a.status == "confirmed" and a.end_at >= now]
    past = [
        a
        for a in rows
        if a.status in ("completed", "no_show") or (a.status == "confirmed" and a.end_at < now)
    ]
    other = [a for a in rows if a.status in ("cancelled", "rescheduled")]
    handoffs = list(
        db.scalars(
            select(HandoffRequest)
            .where(
                HandoffRequest.patient_id == patient_id,
                HandoffRequest.status.in_(("open", "in_progress")),
            )
            .order_by(HandoffRequest.created_at)
        )
    )
    AuditService.record(
        db, actor, actions.PATIENT_VIEWED, "patient", patient_id, metadata={"view": "profile"}
    )
    today = now.astimezone(clinic_tz()).date()
    return PatientOverview(
        patient=patient,
        email=email,
        age=int(age_years(patient.date_of_birth, today)),
        upcoming=upcoming,
        past=list(reversed(past)),
        other=list(reversed(other)),
        completed=sum(a.status == "completed" for a in rows),
        no_shows=sum(a.status == "no_show" for a in rows),
        cancelled=sum(a.status == "cancelled" for a in rows),
        open_handoffs=handoffs,
    )


def list_doctors(db: Session) -> list[Doctor]:
    """List active doctors by name.

    Args:
        db: Database session.

    Returns:
        Active doctors.
    """
    return list(
        db.scalars(select(Doctor).where(Doctor.is_active.is_(True)).order_by(Doctor.display_name))
    )


def list_specialties(db: Session) -> list[Specialty]:
    """List specialties by name.

    Args:
        db: Database session.

    Returns:
        All specialties.
    """
    return list(db.scalars(select(Specialty).order_by(Specialty.name)))


def list_appointment_types(db: Session) -> list[AppointmentType]:
    """List appointment types.

    Args:
        db: Database session.

    Returns:
        All appointment types, consultation first.
    """
    return list(db.scalars(select(AppointmentType).order_by(AppointmentType.is_followup)))


def slots_by_day(
    db: Session,
    doctor_id: uuid.UUID,
    appointment_type: AppointmentType,
    *,
    days: int = 14,
    include_soon: bool = False,
    exclude_appointment_ids: set[uuid.UUID] | None = None,
    patient_id: uuid.UUID | None = None,
    now: datetime | None = None,
) -> list[tuple[date, list[Slot]]]:
    """List a doctor's bookable slots grouped by clinic-local day.

    Args:
        db: Database session.
        doctor_id: The doctor.
        appointment_type: The appointment type to book.
        days: How many days ahead to search.
        include_soon: Include slots inside the minimum lead time (staff override).
        exclude_appointment_ids: Appointments to ignore when computing availability.
        patient_id: The patient being booked, so times clashing with their own visits are hidden.
        now: Override for the current instant (tests).

    Returns:
        ``(day, slots)`` pairs for days that have at least one slot.
    """
    now = now or utcnow()
    service = SlotService()
    horizon = get_clinic_config().scheduling.horizon_days
    found = service.find_slots(
        db,
        [doctor_id],
        appointment_type,
        now,
        now + timedelta(days=min(days, horizon)),
        now,
        enforce_lead=not include_soon,
        exclude_appointment_ids=exclude_appointment_ids,
        patient_id=patient_id,
    )[doctor_id]
    grouped: dict[date, list[Slot]] = {}
    for slot in found:
        grouped.setdefault(slot.start_at.astimezone(service.tz).date(), []).append(slot)
    return sorted(grouped.items())

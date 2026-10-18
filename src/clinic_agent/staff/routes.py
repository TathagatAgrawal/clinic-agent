"""Staff routes: dashboard, schedule, appointment management and booking for patients."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy.orm import Session

from clinic_agent.auth.deps import StaffActor
from clinic_agent.booking.errors import NotFound, PolicyViolation
from clinic_agent.booking.service import BookingService
from clinic_agent.db.models import AppointmentType
from clinic_agent.db.session import SessionDep
from clinic_agent.handoff.service import REASON_LABELS
from clinic_agent.staff import service
from clinic_agent.web.templating import render

router = APIRouter(prefix="/staff")


def _uuid_or_none(value: str | None) -> uuid.UUID | None:
    """Parse an optional UUID from a query string, treating blanks and bad values as absent.

    Args:
        value: The raw query value.

    Returns:
        The UUID, or None.
    """
    try:
        return uuid.UUID(value) if value else None
    except ValueError:
        return None


def _date_or(value: str | None, default: date) -> date:
    """Parse an optional ISO date from a query string.

    Args:
        value: The raw query value.
        default: Used when the value is missing or invalid.

    Returns:
        The parsed date or the default.
    """
    try:
        return date.fromisoformat(value) if value else default
    except ValueError:
        return default


def _appointment_type(db: Session, code: str | None) -> AppointmentType:
    """Resolve an appointment type by code, defaulting to the first type.

    Args:
        db: Request-scoped database session.
        code: Appointment type code, or None.

    Returns:
        The appointment type.

    Raises:
        NotFound: If no appointment types exist or the code is unknown.
    """
    types = service.list_appointment_types(db)
    if not types:
        raise NotFound("No appointment types are configured.")
    if not code:
        return types[0]
    for appointment_type in types:
        if appointment_type.code == code:
            return appointment_type
    raise NotFound("Appointment type not found.")


@router.get("", response_class=HTMLResponse)
def dashboard(request: Request, db: SessionDep, actor: StaffActor) -> Response:
    """Show the staff dashboard: today's schedule, status counts and open handoffs.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.

    Returns:
        The dashboard page.
    """
    return render(request, "staff_home.html", data=service.dashboard(db, actor))


@router.get("/schedule", response_class=HTMLResponse)
def schedule(
    request: Request,
    db: SessionDep,
    actor: StaffActor,
    start: str | None = None,
    end: str | None = None,
    doctor: str | None = None,
    status: str | None = None,
    specialty: str | None = None,
    followup: str | None = None,
) -> Response:
    """Show the schedule for a date range with filters (a single day is the day view).

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        start: First day (ISO date); defaults to today.
        end: Last day (ISO date); defaults to the first day.
        doctor: Doctor id filter.
        status: Status filter.
        specialty: Specialty id filter.
        followup: ``yes`` or ``no`` to filter on follow-up appointments.

    Returns:
        The schedule page.
    """
    today = service.today_local()
    first = _date_or(start, today)
    last = max(_date_or(end, first), first)
    filters = service.ScheduleFilters(
        start=first,
        end=last,
        doctor_id=_uuid_or_none(doctor),
        status=status if status in service.STATUSES else None,
        specialty_id=_uuid_or_none(specialty),
        followup={"yes": True, "no": False}.get(followup or ""),
    )
    return render(
        request,
        "staff_schedule.html",
        appointments=service.query_schedule(db, actor, filters),
        filters=filters,
        doctors=service.list_doctors(db),
        specialties=service.list_specialties(db),
        statuses=service.STATUSES,
        followup=followup or "",
        today=today,
        tomorrow=today + timedelta(days=1),
        week_end=today + timedelta(days=6),
    )


@router.get("/appointments/new", response_class=HTMLResponse)
def new_appointment(
    request: Request,
    db: SessionDep,
    actor: StaffActor,
    q: str | None = None,
    patient_id: str | None = None,
    doctor_id: str | None = None,
    type_code: str | None = None,
    soon: str | None = None,
) -> Response:
    """Guide staff through choosing a patient, doctor, type and slot.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        q: Patient search text.
        patient_id: The chosen patient.
        doctor_id: The chosen doctor.
        type_code: The chosen appointment type code.
        soon: ``1`` to include slots inside the minimum lead time.

    Returns:
        The booking page for the current step.
    """
    patients = service.search_patients(db, actor, q) if q else []
    chosen_patient_id = _uuid_or_none(patient_id)
    patient = service.get_patient(db, actor, chosen_patient_id)[0] if chosen_patient_id else None
    doctor = next((d for d in service.list_doctors(db) if str(d.id) == doctor_id), None)
    appointment_type = _appointment_type(db, type_code)
    days = []
    if patient and doctor:
        days = service.slots_by_day(
            db, doctor.id, appointment_type, include_soon=soon == "1", patient_id=patient.id
        )
    return render(
        request,
        "staff_new_appointment.html",
        q=q or "",
        patients=patients,
        patient=patient,
        doctor=doctor,
        doctors=service.list_doctors(db),
        types=service.list_appointment_types(db),
        appointment_type=appointment_type,
        days=days,
        soon=soon == "1",
        key=uuid.uuid4().hex,
    )


@router.post("/appointments/new")
def create_appointment(
    db: SessionDep,
    actor: StaffActor,
    patient_id: Annotated[uuid.UUID, Form()],
    doctor_id: Annotated[uuid.UUID, Form()],
    type_code: Annotated[str, Form()],
    start_at: Annotated[datetime, Form()],
    key: Annotated[str, Form()],
    override_reason: Annotated[str, Form()] = "",
) -> Response:
    """Book the chosen slot for the patient.

    Args:
        db: Request-scoped database session.
        actor: The signed-in staff user.
        patient_id: The patient.
        doctor_id: The doctor.
        type_code: The appointment type code.
        start_at: The slot start (ISO timestamp with offset).
        key: Idempotency key generated when the page was rendered.
        override_reason: Reason for booking inside the minimum lead time, if applicable.

    Returns:
        A redirect to the new appointment's staff page.
    """
    appointment_type = _appointment_type(db, type_code)
    appointment = BookingService().book(
        db,
        actor,
        patient_id=patient_id,
        doctor_id=doctor_id,
        appointment_type_id=appointment_type.id,
        start_at=start_at,
        idempotency_key=f"staff:{key}",
        override_reason=override_reason or None,
    )
    return RedirectResponse(f"/staff/appointments/{appointment.id}", status_code=303)


@router.get("/appointments/{appointment_id}", response_class=HTMLResponse)
def appointment_detail(
    request: Request, db: SessionDep, actor: StaffActor, appointment_id: uuid.UUID
) -> Response:
    """Show an appointment with patient details, links and audit history.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        appointment_id: The appointment id.

    Returns:
        The staff appointment page.
    """
    detail = service.get_appointment_detail(db, actor, appointment_id)
    return render(request, "staff_appointment.html", detail=detail)


@router.post("/appointments/{appointment_id}/cancel")
def cancel(
    db: SessionDep,
    actor: StaffActor,
    appointment_id: uuid.UUID,
    version: Annotated[int, Form()],
    reason: Annotated[str, Form()] = "",
) -> Response:
    """Cancel an appointment on behalf of the clinic.

    Args:
        db: Request-scoped database session.
        actor: The signed-in staff user.
        appointment_id: The appointment id.
        version: The appointment version the form was loaded with.
        reason: Reason; required inside the patient cutoff window.

    Returns:
        A redirect back to the appointment page.
    """
    BookingService().cancel(db, actor, appointment_id, reason=reason, expected_version=version)
    return RedirectResponse(f"/staff/appointments/{appointment_id}", status_code=303)


@router.post("/appointments/{appointment_id}/status")
def change_status(
    db: SessionDep,
    actor: StaffActor,
    appointment_id: uuid.UUID,
    action: Annotated[str, Form()],
    version: Annotated[int, Form()],
    reason: Annotated[str, Form()] = "",
) -> Response:
    """Check a patient in or mark the appointment completed or no-show.

    Args:
        db: Request-scoped database session.
        actor: The signed-in staff user.
        appointment_id: The appointment id.
        action: ``check_in``, ``completed`` or ``no_show``.
        version: The appointment version the form was loaded with.
        reason: Optional note.

    Returns:
        A redirect back to the appointment page.

    Raises:
        PolicyViolation: If the action is not recognised.
    """
    booking = BookingService()
    if action == "check_in":
        booking.check_in(db, actor, appointment_id)
    elif action in ("completed", "no_show"):
        booking.set_status(
            db, actor, appointment_id, action, reason=reason, expected_version=version
        )
    else:
        raise PolicyViolation("bad_action", "Unknown action.")
    return RedirectResponse(f"/staff/appointments/{appointment_id}", status_code=303)


@router.get("/appointments/{appointment_id}/reschedule", response_class=HTMLResponse)
def reschedule_form(
    request: Request,
    db: SessionDep,
    actor: StaffActor,
    appointment_id: uuid.UUID,
    doctor_id: str | None = None,
) -> Response:
    """Show available slots to move an appointment to.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        appointment_id: The appointment id.
        doctor_id: Doctor to search; defaults to the appointment's doctor.

    Returns:
        The reschedule page with slots grouped by day.
    """
    detail = service.get_appointment_detail(db, actor, appointment_id)
    appointment = detail.appointment
    chosen = _uuid_or_none(doctor_id) or appointment.doctor_id
    days = service.slots_by_day(
        db,
        chosen,
        appointment.appointment_type,
        include_soon=True,
        exclude_appointment_ids={appointment.id},
        patient_id=appointment.patient_id,
    )
    return render(
        request,
        "staff_reschedule.html",
        detail=detail,
        doctors=service.list_doctors(db),
        chosen_doctor_id=chosen,
        days=days,
        key=uuid.uuid4().hex,
    )


@router.post("/appointments/{appointment_id}/reschedule")
def reschedule(
    db: SessionDep,
    actor: StaffActor,
    appointment_id: uuid.UUID,
    doctor_id: Annotated[uuid.UUID, Form()],
    start_at: Annotated[datetime, Form()],
    version: Annotated[int, Form()],
    key: Annotated[str, Form()],
    reason: Annotated[str, Form()] = "",
) -> Response:
    """Move an appointment to the chosen slot.

    Args:
        db: Request-scoped database session.
        actor: The signed-in staff user.
        appointment_id: The appointment id.
        doctor_id: The doctor for the new slot.
        start_at: The new start (ISO timestamp with offset).
        version: The appointment version the form was loaded with.
        key: Idempotency key generated when the page was rendered.
        reason: Reason; required inside the patient cutoff window.

    Returns:
        A redirect to the new appointment's staff page.
    """
    new = BookingService().reschedule(
        db,
        actor,
        appointment_id,
        new_doctor_id=doctor_id,
        new_start_at=start_at,
        idempotency_key=f"staff-resched:{key}",
        reason=reason,
        expected_version=version,
    )
    return RedirectResponse(f"/staff/appointments/{new.id}", status_code=303)


@router.get("/patients/{patient_id}", response_class=HTMLResponse)
def patient_page(
    request: Request, db: SessionDep, actor: StaffActor, patient_id: uuid.UUID
) -> Response:
    """Show a patient's basic details and appointment history.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        patient_id: The patient id.

    Returns:
        The patient page.
    """
    return render(
        request,
        "staff_patient.html",
        overview=service.patient_overview(db, actor, patient_id),
        reasons=REASON_LABELS,
    )


@router.get("/patients", response_class=HTMLResponse)
def patients(request: Request, db: SessionDep, actor: StaffActor, q: str | None = None) -> Response:
    """Search patients by name, phone or email.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in staff user.
        q: Search text.

    Returns:
        The patient search page.
    """
    results = service.search_patients(db, actor, q) if q else []
    return render(request, "staff_patients.html", q=q or "", results=results)

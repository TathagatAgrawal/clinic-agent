"""Admin routes: doctors, weekly hours, time off and appointment types."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.admin import service
from clinic_agent.admin.service import DoctorInput
from clinic_agent.auth.deps import AdminActor
from clinic_agent.booking.errors import PolicyViolation
from clinic_agent.db.models import Appointment
from clinic_agent.db.session import SessionDep
from clinic_agent.web.templating import render

router = APIRouter(prefix="/admin")


def _int_or_none(value: str) -> int | None:
    """Parse an optional whole number from a form field.

    Args:
        value: The submitted text; blank means absent.

    Returns:
        The number, or None.

    Raises:
        PolicyViolation: If the text is not a whole number.
    """
    if not value.strip():
        return None
    try:
        return int(value)
    except ValueError:
        raise PolicyViolation("bad_number", f"'{value}' is not a whole number.") from None


def _date(value: str) -> date:
    """Parse an ISO date from a form field.

    Args:
        value: The submitted text.

    Returns:
        The date.

    Raises:
        PolicyViolation: If the text is not a date.
    """
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise PolicyViolation("bad_dates", "Enter dates as year-month-day.") from None


def _conflicts_page(
    request: Request, title: str, doctor_id: uuid.UUID, conflicts: list[Appointment], intro: str
) -> Response:
    """Render the page shown after a change that may clash with existing appointments.

    Args:
        request: The current request.
        title: Page heading.
        doctor_id: The doctor, for the link back.
        conflicts: Appointments that clash with the change.
        intro: One sentence describing what was saved.

    Returns:
        The rendered page.
    """
    return render(
        request,
        "admin_saved.html",
        title=title,
        doctor_id=doctor_id,
        conflicts=conflicts,
        intro=intro,
    )


@router.get("", response_class=HTMLResponse)
def overview(request: Request, db: SessionDep, actor: AdminActor) -> Response:
    """List doctors and appointment types.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in admin.

    Returns:
        The admin overview page.
    """
    return render(
        request,
        "admin_home.html",
        doctors=service.list_doctors(db, actor),
        types=service.list_appointment_types(db, actor),
    )


@router.get("/doctors/new", response_class=HTMLResponse)
def new_doctor_form(request: Request, db: SessionDep, actor: AdminActor) -> Response:
    """Show the empty doctor form.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in admin.

    Returns:
        The form page.
    """
    return render(request, "admin_doctor_new.html", specialties=service.list_specialties(db, actor))


def _profile(
    display_name: str,
    focus_text: str,
    specialty_ids: list[uuid.UUID],
    primary_specialty_id: str,
    title: str,
    bio_text: str,
    years_experience: str,
    languages: str,
    is_active: str,
) -> DoctorInput:
    """Build a profile input from raw form values.

    Args:
        display_name: Name shown to patients.
        focus_text: What the doctor treats.
        specialty_ids: Ticked specialties.
        primary_specialty_id: The chosen primary specialty (blank if none).
        title: Optional title.
        bio_text: Optional biography.
        years_experience: Optional number, as text.
        languages: Comma-separated language codes.
        is_active: ``"1"`` when the active box is ticked.

    Returns:
        The input record.

    Raises:
        PolicyViolation: If the primary id or the experience is malformed.
    """
    try:
        primary = uuid.UUID(primary_specialty_id) if primary_specialty_id else None
    except ValueError:
        raise PolicyViolation("primary_required", "Choose a primary specialty.") from None
    return DoctorInput(
        display_name=display_name,
        focus_text=focus_text,
        specialty_ids=specialty_ids,
        primary_specialty_id=primary,
        title=title,
        bio_text=bio_text,
        years_experience=_int_or_none(years_experience),
        languages=languages,
        is_active=is_active == "1",
    )


@router.post("/doctors")
def create_doctor(
    db: SessionDep,
    actor: AdminActor,
    display_name: Annotated[str, Form()],
    focus_text: Annotated[str, Form()],
    specialty_ids: Annotated[list[uuid.UUID] | None, Form()] = None,
    primary_specialty_id: Annotated[str, Form()] = "",
    title: Annotated[str, Form()] = "",
    bio_text: Annotated[str, Form()] = "",
    years_experience: Annotated[str, Form()] = "",
    languages: Annotated[str, Form()] = "en",
    is_active: Annotated[str, Form()] = "",
) -> Response:
    """Create a doctor and open their page to set hours.

    Args:
        db: Request-scoped database session.
        actor: The signed-in admin.
        display_name: Name shown to patients.
        focus_text: What the doctor treats.
        specialty_ids: Ticked specialties.
        primary_specialty_id: The primary specialty.
        title: Optional title.
        bio_text: Optional biography.
        years_experience: Optional years, as text.
        languages: Comma-separated language codes.
        is_active: ``"1"`` if the doctor should be bookable.

    Returns:
        A redirect to the new doctor's page.
    """
    data = _profile(
        display_name, focus_text, specialty_ids or [], primary_specialty_id, title, bio_text,
        years_experience, languages, is_active,
    )  # fmt: skip
    doctor = service.create_doctor(db, actor, data)
    return RedirectResponse(f"/admin/doctors/{doctor.id}", status_code=303)


@router.get("/doctors/{doctor_id}", response_class=HTMLResponse)
def doctor_page(
    request: Request, db: SessionDep, actor: AdminActor, doctor_id: uuid.UUID
) -> Response:
    """Show a doctor's profile, hours and time off.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in admin.
        doctor_id: The doctor.

    Returns:
        The doctor page.
    """
    return render(
        request,
        "admin_doctor.html",
        detail=service.doctor_detail(db, actor, doctor_id),
        specialties=service.list_specialties(db, actor),
        weekdays=service.WEEKDAYS,
    )


@router.post("/doctors/{doctor_id}")
def update_doctor(
    db: SessionDep,
    actor: AdminActor,
    doctor_id: uuid.UUID,
    display_name: Annotated[str, Form()],
    focus_text: Annotated[str, Form()],
    specialty_ids: Annotated[list[uuid.UUID] | None, Form()] = None,
    primary_specialty_id: Annotated[str, Form()] = "",
    title: Annotated[str, Form()] = "",
    bio_text: Annotated[str, Form()] = "",
    years_experience: Annotated[str, Form()] = "",
    languages: Annotated[str, Form()] = "en",
    is_active: Annotated[str, Form()] = "",
) -> Response:
    """Save a doctor's profile.

    Args:
        db: Request-scoped database session.
        actor: The signed-in admin.
        doctor_id: The doctor.
        display_name: Name shown to patients.
        focus_text: What the doctor treats.
        specialty_ids: Ticked specialties.
        primary_specialty_id: The primary specialty.
        title: Optional title.
        bio_text: Optional biography.
        years_experience: Optional years, as text.
        languages: Comma-separated language codes.
        is_active: ``"1"`` if the doctor should be bookable.

    Returns:
        A redirect back to the doctor's page.
    """
    data = _profile(
        display_name, focus_text, specialty_ids or [], primary_specialty_id, title, bio_text,
        years_experience, languages, is_active,
    )  # fmt: skip
    service.update_doctor(db, actor, doctor_id, data)
    return RedirectResponse(f"/admin/doctors/{doctor_id}", status_code=303)


@router.post("/doctors/{doctor_id}/hours")
def save_hours(
    request: Request,
    db: SessionDep,
    actor: AdminActor,
    doctor_id: uuid.UUID,
    hours_0: Annotated[str, Form()] = "",
    hours_1: Annotated[str, Form()] = "",
    hours_2: Annotated[str, Form()] = "",
    hours_3: Annotated[str, Form()] = "",
    hours_4: Annotated[str, Form()] = "",
    hours_5: Annotated[str, Form()] = "",
    hours_6: Annotated[str, Form()] = "",
) -> Response:
    """Replace the weekly hours and report appointments that no longer fit.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in admin.
        doctor_id: The doctor.
        hours_0: Monday hours text.
        hours_1: Tuesday hours text.
        hours_2: Wednesday hours text.
        hours_3: Thursday hours text.
        hours_4: Friday hours text.
        hours_5: Saturday hours text.
        hours_6: Sunday hours text.

    Returns:
        The confirmation page listing any appointments outside the new hours.
    """
    texts = [hours_0, hours_1, hours_2, hours_3, hours_4, hours_5, hours_6]
    conflicts = service.set_weekly_hours(db, actor, doctor_id, dict(enumerate(texts)))
    return _conflicts_page(
        request, "Weekly hours saved", doctor_id, conflicts,
        "The new hours apply to all future slots. Confirmed appointments outside them are listed "
        "below; they were not changed.",
    )  # fmt: skip


@router.post("/doctors/{doctor_id}/time-off")
def add_time_off(
    request: Request,
    db: SessionDep,
    actor: AdminActor,
    doctor_id: uuid.UUID,
    first_day: Annotated[str, Form()],
    last_day: Annotated[str, Form()],
    kind: Annotated[str, Form()] = "leave",
    note: Annotated[str, Form()] = "",
) -> Response:
    """Block days for a doctor and report appointments that clash.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in admin.
        doctor_id: The doctor.
        first_day: First blocked day.
        last_day: Last blocked day.
        kind: ``leave`` or ``blocked``.
        note: Optional note.

    Returns:
        The confirmation page listing clashing appointments.
    """
    conflicts = service.add_time_off(
        db, actor, doctor_id,
        first_day=_date(first_day), last_day=_date(last_day), kind=kind, note=note,
    )  # fmt: skip
    return _conflicts_page(
        request,
        "Time off saved",
        doctor_id,
        conflicts,
        "No new slots will be offered in that period. Confirmed appointments inside it are "
        "listed below; they were not cancelled.",
    )


@router.post("/time-off/{exception_id}/delete")
def delete_time_off(db: SessionDep, actor: AdminActor, exception_id: uuid.UUID) -> Response:
    """Remove a leave or blocked period.

    Args:
        db: Request-scoped database session.
        actor: The signed-in admin.
        exception_id: The period.

    Returns:
        A redirect back to the doctor's page.
    """
    doctor_id = service.remove_time_off(db, actor, exception_id)
    return RedirectResponse(f"/admin/doctors/{doctor_id}", status_code=303)


@router.post("/appointment-types/{type_id}")
def update_type(
    db: SessionDep,
    actor: AdminActor,
    type_id: uuid.UUID,
    name: Annotated[str, Form()],
    duration_minutes: Annotated[int, Form()],
    buffer_minutes: Annotated[int, Form()],
) -> Response:
    """Save an appointment type's name, length and buffer.

    Args:
        db: Request-scoped database session.
        actor: The signed-in admin.
        type_id: The appointment type.
        name: Display name.
        duration_minutes: Visit length.
        buffer_minutes: Gap after the visit.

    Returns:
        A redirect to the admin overview.
    """
    service.update_appointment_type(
        db, actor, type_id, name=name, duration_minutes=duration_minutes,
        buffer_minutes=buffer_minutes,
    )  # fmt: skip
    return RedirectResponse("/admin", status_code=303)

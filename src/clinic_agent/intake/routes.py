"""Patient intake routes: the booking form, clarification, summary confirmation and handoff."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinic_agent.auth.deps import PatientActor
from clinic_agent.booking.errors import (
    NotFound,
    OfferExpired,
    PatientOverlap,
    PolicyViolation,
    SlotUnavailable,
)
from clinic_agent.booking.service import BookingService
from clinic_agent.clock import utcnow
from clinic_agent.config import get_clinic_config, get_copy
from clinic_agent.db.models import (
    Appointment,
    AppointmentType,
    Doctor,
    DoctorSpecialty,
    Intake,
    Patient,
    RoutingDecision,
    SlotOffer,
    Specialty,
)
from clinic_agent.db.session import SessionDep
from clinic_agent.directory.service import LANGUAGE_NAMES
from clinic_agent.intake import schemas
from clinic_agent.intake.errors import IntakeError
from clinic_agent.intake.service import IntakeService, parse_symptoms
from clinic_agent.matching.service import MatchingService
from clinic_agent.safety.engine import get_safety_engine
from clinic_agent.scheduling.offers import live_offers
from clinic_agent.scheduling.policy import cutoff_message
from clinic_agent.web.templating import render

router = APIRouter(prefix="/book")


def _none_if_blank(value: str | None) -> str | None:
    """Convert blank form values to None.

    Args:
        value: The raw form value.

    Returns:
        The stripped value, or None if blank.
    """
    value = (value or "").strip()
    return value or None


def _uuid_or_none(value: str | None) -> uuid.UUID | None:
    """Parse an optional UUID form value.

    Args:
        value: The raw form value.

    Returns:
        The UUID, or None if blank.

    Raises:
        IntakeError: If the value is present but not a valid id.
    """
    value = _none_if_blank(value)
    if value is None:
        return None
    try:
        return uuid.UUID(value)
    except ValueError as error:
        raise IntakeError("That doctor choice is not valid.") from error


def _options(db: Session) -> dict[str, Any]:
    """Collect the choices shown on the form and summary pages.

    Args:
        db: Database session.

    Returns:
        Template variables: doctors, languages and display labels.
    """
    doctors = list(
        db.scalars(select(Doctor).where(Doctor.is_active.is_(True)).order_by(Doctor.display_name))
    )
    codes = sorted(set(db.scalars(select(func.unnest(Doctor.languages)).where(Doctor.is_active))))
    return {
        "doctors": doctors,
        "languages": [(code, LANGUAGE_NAMES.get(code, code)) for code in codes],
        "duration_labels": schemas.DURATION_LABELS,
        "severity_labels": schemas.SEVERITY_LABELS,
        "day_labels": schemas.DAY_LABELS,
        "part_labels": schemas.PART_LABELS,
    }


def _prefill(intake: Intake | None) -> dict[str, Any]:
    """Build form default values from an earlier intake.

    Args:
        intake: The intake to copy values from, or None for an empty form.

    Returns:
        A dictionary of default values for the form template.
    """
    if intake is None:
        return {"days": [], "parts": []}
    prefs = intake.time_preferences or {}
    return {
        "concern": intake.patient_wording,
        "duration_bucket": intake.duration_bucket or "",
        "severity": intake.severity or "",
        "days": prefs.get("days_of_week", []),
        "parts": prefs.get("parts_of_day", []),
        "language": intake.language_preference or "",
        "doctor_id": str(intake.requested_doctor_id or ""),
    }


def _notice_needed(patient: Patient) -> bool:
    """Report whether the patient must still acknowledge the current AI-intake notice.

    Args:
        patient: The patient.

    Returns:
        True if the stored notice version differs from the current one.
    """
    return patient.ai_notice_version != get_clinic_config().notice_versions.ai_intake_notice


def _form_page(
    request: Request,
    db: Session,
    patient: Patient,
    values: dict[str, Any],
    error: str | None = None,
    status_code: int = 200,
    parent: Appointment | None = None,
    msg: str | None = None,
) -> Response:
    """Render the booking form.

    Args:
        request: The current request.
        db: Database session.
        patient: The signed-in patient.
        values: Default values for the form fields.
        error: Optional error message.
        status_code: HTTP status for the response.
        parent: The completed visit when the form is in follow-up mode.
        msg: Optional notice key (``followup_not_available``).

    Returns:
        The form page.
    """
    clinic = get_clinic_config()
    followup_window = clinic.booking_policy.followup_window_days
    return render(
        request,
        "book_form.html",
        status_code=status_code,
        values=values,
        error=error,
        parent=parent,
        parent_doctor=db.get(Doctor, parent.doctor_id) if parent else None,
        followup_window=followup_window,
        followup_unavailable=msg == "followup_not_available",
        notice_needed=_notice_needed(patient),
        ai_notice=get_copy().messages["ai_notice"],
        min_chars=clinic.intake.concern_min_chars,
        max_chars=clinic.intake.concern_max_chars,
        **_options(db),
    )


def _patient(db: Session, actor: PatientActor) -> Patient:
    """Load the signed-in patient's profile.

    Args:
        db: Database session.
        actor: The signed-in patient.

    Returns:
        The patient profile.
    """
    patient = db.get(Patient, actor.patient_id)
    assert patient is not None
    return patient


@router.get("", response_class=HTMLResponse)
def form(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    from_intake: str | None = None,
    followup_of: str | None = None,
    msg: str | None = None,
    doctor_id: str | None = None,
) -> Response:
    """Show the booking form, optionally pre-filled from an earlier request.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        from_intake: Id of an earlier intake to copy values from (for "edit my description").
        followup_of: Id of a completed appointment to open the form in follow-up mode.
        msg: Optional notice key (``followup_not_available``).
        doctor_id: Id of a doctor to pre-select as the preferred doctor (from the doctors page).

    Returns:
        The booking form page.
    """
    earlier = None
    if from_intake:
        try:
            earlier = IntakeService().get(db, actor, uuid.UUID(from_intake))
        except (ValueError, NotFound):  # unknown or foreign ids simply give an empty form
            earlier = None
    parent = None
    if followup_of:
        try:
            parent = IntakeService().followup_parent(db, actor, uuid.UUID(followup_of))
        except (ValueError, NotFound, PolicyViolation):
            return RedirectResponse("/book?msg=followup_not_available", status_code=303)
    elif earlier is not None and earlier.kind == "followup" and earlier.parent_appointment_id:
        try:
            parent = IntakeService().followup_parent(db, actor, earlier.parent_appointment_id)
        except (NotFound, PolicyViolation):
            parent = None
    values = _prefill(earlier)
    if doctor_id and not values.get("doctor_id"):
        values["doctor_id"] = doctor_id
    return _form_page(request, db, _patient(db, actor), values, parent=parent, msg=msg)


@router.post("")
def submit(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    concern: Annotated[str, Form()],
    duration_bucket: Annotated[str, Form()] = "",
    severity: Annotated[str, Form()] = "",
    days: Annotated[list[str] | None, Form()] = None,
    parts: Annotated[list[str] | None, Form()] = None,
    language: Annotated[str, Form()] = "",
    doctor_id: Annotated[str, Form()] = "",
    notice_ack: Annotated[str, Form()] = "",
    followup_of: Annotated[str, Form()] = "",
) -> Response:
    """Submit the booking form.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        concern: The free-text description.
        duration_bucket: Selected duration, or blank.
        severity: Selected severity, or blank.
        days: Preferred days of the week.
        parts: Preferred parts of the day.
        language: Preferred language code, or blank.
        doctor_id: Preferred doctor id, or blank.
        notice_ack: Non-blank if the AI notice box was ticked.
        followup_of: Id of the completed visit when this is a follow-up, or blank.

    Returns:
        A redirect to the request's page, or the form again with an error (400).
    """
    values = {
        "concern": concern,
        "duration_bucket": duration_bucket,
        "severity": severity,
        "days": days or [],
        "parts": parts or [],
        "language": language,
        "doctor_id": doctor_id,
    }
    patient = _patient(db, actor)
    service = IntakeService()
    parent: Appointment | None = None
    try:
        parent_id = _uuid_or_none(followup_of)
        if parent_id is not None:
            parent = service.followup_parent(db, actor, parent_id)
        form_data = schemas.IntakeForm(
            kind="followup" if parent else "new",
            parent_appointment_id=parent.id if parent else None,
            concern=concern,
            duration_bucket=_none_if_blank(duration_bucket),  # type: ignore[arg-type]
            severity=_none_if_blank(severity),  # type: ignore[arg-type]
            time_preferences=schemas.TimePreferences(
                days_of_week=days or [],  # type: ignore[arg-type]
                parts_of_day=parts or [],  # type: ignore[arg-type]
            ),
            language_preference=_none_if_blank(language),
            requested_doctor_id=_uuid_or_none(doctor_id),
            notice_ack=bool(notice_ack),
        )
        intake = service.submit(db, actor, form_data)
    except (ValidationError, IntakeError, PolicyViolation) as error:
        message = (
            str(error)
            if isinstance(error, IntakeError | PolicyViolation)
            else "Please check the form."
        )
        return _form_page(
            request, db, patient, values, error=message, status_code=400, parent=parent
        )
    return RedirectResponse(f"/book/{intake.id}", status_code=303)


OFFER_NOTICES = {
    "slot_taken": "That time was just taken. Here are fresh options.",
    "clash": "That time now overlaps another appointment you have. Here are fresh options.",
}


def _offer_views(db: Session, intake: Intake) -> list[dict[str, Any]]:
    """Load the intake's open, unexpired offers with doctor and specialty names.

    Args:
        db: Database session.
        intake: The intake.

    Returns:
        One dictionary per offer with ``offer``, ``doctor``, ``specialties`` and
        ``appointment_type`` keys, in rank order.
    """
    offers = live_offers(db, patient_id=intake.patient_id, intake_id=intake.id, now=utcnow())
    views = []
    for offer in offers:
        doctor = db.get(Doctor, offer.doctor_id)
        names = list(
            db.scalars(
                select(Specialty.name)
                .join(DoctorSpecialty, DoctorSpecialty.specialty_id == Specialty.id)
                .where(DoctorSpecialty.doctor_id == offer.doctor_id)
                .order_by(DoctorSpecialty.is_primary.desc())
            )
        )
        views.append(
            {
                "offer": offer,
                "doctor": doctor,
                "specialties": names,
                "appointment_type": db.get(AppointmentType, offer.appointment_type_id),
            }
        )
    return views


def _routing_notices(db: Session, intake: Intake) -> list[str]:
    """Explain, in plain language, how the options were chosen when it matters to the patient.

    Args:
        db: Database session.
        intake: The intake.

    Returns:
        Messages derived from the latest routing decision's reason codes.
    """
    decision = db.scalar(
        select(RoutingDecision)
        .where(RoutingDecision.intake_id == intake.id)
        .order_by(RoutingDecision.created_at.desc())
    )
    if decision is None:
        return []
    codes = set(decision.reason_codes)
    notices = []
    if "PREFERRED_DOCTOR_NO_SLOTS" in codes:
        doctor_id = intake.requested_doctor_id
        previous = False
        if doctor_id is None and intake.kind == "followup" and intake.parent_appointment_id:
            parent = db.get(Appointment, intake.parent_appointment_id)
            doctor_id, previous = (parent.doctor_id if parent else None), True
        doctor = db.get(Doctor, doctor_id) if doctor_id else None
        who = doctor.display_name if doctor else "The doctor you asked for"
        if previous:
            notices.append(
                f"{who}, your previous doctor, has no openings soon. These are other doctors in "
                "the same department. You can also ask a receptionist to help."
            )
        else:
            notices.append(f"{who} has no openings soon, so these are other options.")
    if codes & {"LOW_CONFIDENCE_DEFAULT", "GENERALIST_PREFERRED", "MATCHING_UNAVAILABLE"}:
        notices.append(
            "We matched you with General Medicine, a good place to start. "
            "They can refer you to a specialist if you need one."
        )
    if "OUTSIDE_PREFERRED_TIMES" in codes:
        notices.append("We could not find openings that fit your preferred times.")
    return notices


@router.get("/{intake_id}", response_class=HTMLResponse)
def view(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    intake_id: uuid.UUID,
    msg: str | None = None,
) -> Response:
    """Show the page that matches the request's current status.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.
        msg: Optional notice key (``slot_taken`` or ``clash``) shown above the offers.

    Returns:
        The clarification, summary, escalation, offers or finished page.
    """
    intake = IntakeService().get(db, actor, intake_id)
    patient = _patient(db, actor)
    if intake.status == "booked":
        booked = db.scalar(select(Appointment.id).where(Appointment.intake_id == intake.id))
        if booked:
            return RedirectResponse(f"/appointments/{booked}?notice=booked", status_code=303)
    parent = (
        db.get(Appointment, intake.parent_appointment_id) if intake.parent_appointment_id else None
    )
    if intake.status == "offers_ready":
        MatchingService().refresh_if_expired(db, actor, intake)
        db.refresh(intake)
        if intake.status == "offers_ready":
            return render(
                request,
                "book_offers.html",
                intake=intake,
                offers=_offer_views(db, intake),
                notices=_routing_notices(db, intake),
                notice_text=OFFER_NOTICES.get(msg or ""),
                parent=parent,
                max_offers=get_clinic_config().scheduling.max_offers,
            )
    if intake.status == "needs_clarification":
        return render(request, "book_clarify.html", intake=intake)
    if intake.status == "awaiting_confirm":
        return render(
            request,
            "book_summary.html",
            intake=intake,
            symptoms_text=", ".join(intake.symptoms),
            parent=parent,
            prefs=intake.time_preferences or {},
            error=None,
            **_options(db),
        )
    if intake.status == "escalated":
        engine = get_safety_engine()
        if intake.safety_disposition == "routine":
            guidance = None
        else:
            result = engine.result_for_rules(intake.safety_rule_ids, intake.safety_disposition)
            guidance = engine.guidance_text(result.guidance_key, intake.safety_disposition)
        return render(
            request,
            "book_escalated.html",
            intake=intake,
            guidance=guidance,
            urgent=intake.safety_disposition == "urgent",
            patient=patient,
        )
    if intake.status in ("confirmed", "offers_ready"):
        return render(request, "book_confirmed.html", intake=intake)
    return render(request, "book_finished.html", intake=intake)


@router.post("/{intake_id}/clarify")
def clarify(
    db: SessionDep,
    actor: PatientActor,
    intake_id: uuid.UUID,
    action: Annotated[str, Form()],
    answer: Annotated[str, Form()] = "",
) -> Response:
    """Answer or skip the clarification question.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.
        action: ``answer`` or ``skip``.
        answer: The answer text.

    Returns:
        A redirect to the request's page.
    """
    IntakeService().answer_clarification(db, actor, intake_id, answer, skip=action == "skip")
    return RedirectResponse(f"/book/{intake_id}", status_code=303)


@router.post("/{intake_id}/confirm")
def confirm(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    intake_id: uuid.UUID,
    concern_summary: Annotated[str, Form()],
    symptoms: Annotated[str, Form()] = "",
    duration_bucket: Annotated[str, Form()] = "",
    severity: Annotated[str, Form()] = "",
    days: Annotated[list[str] | None, Form()] = None,
    parts: Annotated[list[str] | None, Form()] = None,
    language: Annotated[str, Form()] = "",
    doctor_id: Annotated[str, Form()] = "",
) -> Response:
    """Confirm the (possibly edited) summary.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.
        concern_summary: The summary text as edited.
        symptoms: Comma-separated symptom phrases.
        duration_bucket: Selected duration, or blank.
        severity: Selected severity, or blank.
        days: Preferred days of the week.
        parts: Preferred parts of the day.
        language: Preferred language code, or blank.
        doctor_id: Preferred doctor id, or blank.

    Returns:
        A redirect to the request's page, or the summary again with an error (400).
    """
    service = IntakeService()
    try:
        edits = schemas.SummaryEdits(
            concern_summary=concern_summary,
            symptoms=parse_symptoms(symptoms),
            duration_bucket=_none_if_blank(duration_bucket),  # type: ignore[arg-type]
            severity=_none_if_blank(severity),  # type: ignore[arg-type]
            time_preferences=schemas.TimePreferences(
                days_of_week=days or [],  # type: ignore[arg-type]
                parts_of_day=parts or [],  # type: ignore[arg-type]
            ),
            language_preference=_none_if_blank(language),
            requested_doctor_id=_uuid_or_none(doctor_id),
        )
        service.confirm_summary(db, actor, intake_id, edits)
    except (ValidationError, IntakeError) as error:
        intake = service.get(db, actor, intake_id)
        message = str(error) if isinstance(error, IntakeError) else "Please check the form."
        return render(
            request,
            "book_summary.html",
            status_code=400,
            intake=intake,
            symptoms_text=symptoms,
            parent=db.get(Appointment, intake.parent_appointment_id)
            if intake.parent_appointment_id
            else None,
            prefs={"days_of_week": days or [], "parts_of_day": parts or []},
            error=message,
            **_options(db),
        )
    return RedirectResponse(f"/book/{intake_id}", status_code=303)


@router.post("/{intake_id}/handoff")
def handoff(db: SessionDep, actor: PatientActor, intake_id: uuid.UUID) -> Response:
    """Ask for a receptionist to take over.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.

    Returns:
        A redirect to the request's page.
    """
    IntakeService().request_human(db, actor, intake_id)
    return RedirectResponse(f"/book/{intake_id}", status_code=303)


@router.get("/{intake_id}/offers/{offer_id}", response_class=HTMLResponse)
def review_offer(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    intake_id: uuid.UUID,
    offer_id: uuid.UUID,
) -> Response:
    """Show one offer for review, with the cancellation policy, before booking.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.
        offer_id: The chosen offer.

    Returns:
        The review page with the confirm button.

    Raises:
        OfferExpired: If the offer is no longer usable.
    """
    intake = IntakeService().get(db, actor, intake_id)
    views = [v for v in _offer_views(db, intake) if v["offer"].id == offer_id]
    if not views:
        raise OfferExpired
    return render(
        request,
        "book_offer.html",
        intake=intake,
        view=views[0],
        policy=cutoff_message(get_clinic_config().booking_policy),
        arrival=get_clinic_config().clinic.arrival_instructions,
    )


@router.post("/{intake_id}/offers/{offer_id}/book")
def book_offer(
    db: SessionDep,
    actor: PatientActor,
    intake_id: uuid.UUID,
    offer_id: uuid.UUID,
) -> Response:
    """Book the chosen offer; if the slot was taken meanwhile, show fresh options.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.
        offer_id: The chosen offer.

    Returns:
        A redirect to the new appointment, or back to the offers with a notice.

    Raises:
        NotFound: If the offer does not belong to this intake and patient.
    """
    intake = IntakeService().get(db, actor, intake_id)
    offer = db.scalar(
        select(SlotOffer).where(
            SlotOffer.id == offer_id,
            SlotOffer.intake_id == intake.id,
            SlotOffer.patient_id == intake.patient_id,
        )
    )
    if offer is None:
        raise NotFound("Offer not found.")
    try:
        appointment = BookingService().book(
            db,
            actor,
            patient_id=intake.patient_id,
            doctor_id=offer.doctor_id,
            appointment_type_id=offer.appointment_type_id,
            start_at=offer.start_at,
            idempotency_key=f"offer:{offer.id}",
            parent_appointment_id=intake.parent_appointment_id,
            intake_id=intake.id,
            offer_id=offer.id,
        )
    except (SlotUnavailable, OfferExpired, PatientOverlap) as error:
        MatchingService().match(db, actor, intake)
        reason = "clash" if isinstance(error, PatientOverlap) else "slot_taken"
        return RedirectResponse(f"/book/{intake.id}?msg={reason}", status_code=303)
    return RedirectResponse(f"/appointments/{appointment.id}?notice=booked", status_code=303)


@router.post("/{intake_id}/more-times")
def more_times(db: SessionDep, actor: PatientActor, intake_id: uuid.UUID) -> Response:
    """Replace the offers with different times from across the booking horizon.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        intake_id: The intake id.

    Returns:
        A redirect to the request's page.
    """
    intake = IntakeService().get(db, actor, intake_id)
    if intake.status == "offers_ready":
        MatchingService().more_times(db, actor, intake)
    return RedirectResponse(f"/book/{intake.id}", status_code=303)

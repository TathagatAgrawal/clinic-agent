"""Patient portal routes: appointments, cancel, reschedule and notices."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from clinic_agent.auth.deps import PatientActor
from clinic_agent.booking.errors import OfferExpired, PatientOverlap, SlotUnavailable
from clinic_agent.booking.service import BookingService
from clinic_agent.config import get_clinic_config
from clinic_agent.db.session import SessionDep
from clinic_agent.portal import service
from clinic_agent.scheduling.policy import cutoff_message
from clinic_agent.web.templating import render

router = APIRouter()

NOTICE_TEXT = {
    "booked": "Your appointment is confirmed.",
    "cancelled": "Your appointment has been cancelled.",
    "rescheduled": "Your appointment has been moved to the new time.",
}


@router.get("/appointments", response_class=HTMLResponse)
def appointments(request: Request, db: SessionDep, actor: PatientActor) -> Response:
    """List the patient's appointments.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.

    Returns:
        The appointments page.
    """
    return render(request, "appointments.html", groups=service.list_appointments(db, actor))


@router.get("/appointments/{appointment_id}", response_class=HTMLResponse)
def appointment_detail(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    appointment_id: uuid.UUID,
    notice: str | None = None,
) -> Response:
    """Show one appointment with the actions currently allowed.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment id.
        notice: Optional key of a confirmation banner to show (``booked``, ``cancelled`` or
            ``rescheduled``).

    Returns:
        The appointment page.
    """
    detail = service.get_appointment_detail(db, actor, appointment_id)
    return render(
        request,
        "appointment_detail.html",
        detail=detail,
        banner=NOTICE_TEXT.get(notice or ""),
        arrival=get_clinic_config().clinic.arrival_instructions,
    )


@router.get("/appointments/{appointment_id}/cancel", response_class=HTMLResponse)
def cancel_confirm(
    request: Request, db: SessionDep, actor: PatientActor, appointment_id: uuid.UUID
) -> Response:
    """Ask the patient to confirm cancelling, showing the policy first.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment id.

    Returns:
        The cancellation confirmation page.
    """
    detail = service.get_appointment_detail(db, actor, appointment_id)
    return render(request, "appointment_cancel.html", detail=detail)


@router.post("/appointments/{appointment_id}/cancel")
def cancel(
    db: SessionDep,
    actor: PatientActor,
    appointment_id: uuid.UUID,
    reason: Annotated[str, Form()] = "",
) -> Response:
    """Cancel the appointment.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment id.
        reason: Optional reason given by the patient.

    Returns:
        A redirect to the appointment page with a confirmation banner.
    """
    BookingService().cancel(db, actor, appointment_id, reason=reason)
    return RedirectResponse(f"/appointments/{appointment_id}?notice=cancelled", status_code=303)


@router.post("/appointments/{appointment_id}/followup")
def start_followup(db: SessionDep, actor: PatientActor, appointment_id: uuid.UUID) -> Response:
    """Start a follow-up request linked to a completed visit.

    A visit that is not eligible (not completed, or older than the follow-up window) is handled as
    a new booking instead, with an explanatory notice.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The completed appointment to follow up.

    Returns:
        A redirect to the booking form in follow-up mode, or to the normal form with a notice.

    Raises:
        NotFound: If the appointment is not the patient's.
    """
    detail = service.get_appointment_detail(db, actor, appointment_id)
    if not detail.can_followup:
        return RedirectResponse("/book?msg=followup_not_available", status_code=303)
    return RedirectResponse(f"/book?followup_of={appointment_id}", status_code=303)


@router.get("/appointments/{appointment_id}/reschedule", response_class=HTMLResponse)
def reschedule_options(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    appointment_id: uuid.UUID,
    msg: str | None = None,
) -> Response:
    """Show stored reschedule options with the same doctor.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment to move.
        msg: ``changed`` when a chosen time stopped being available.

    Returns:
        The page listing the offered times.
    """
    appointment, offers = service.create_reschedule_offers(db, actor, appointment_id)
    return render(
        request,
        "reschedule_options.html",
        appointment=appointment,
        offers=offers,
        changed=msg == "changed",
        policy=cutoff_message(get_clinic_config().booking_policy),
    )


@router.get("/appointments/{appointment_id}/reschedule/{offer_id}", response_class=HTMLResponse)
def reschedule_confirm(
    request: Request,
    db: SessionDep,
    actor: PatientActor,
    appointment_id: uuid.UUID,
    offer_id: uuid.UUID,
) -> Response:
    """Ask the patient to confirm moving to the chosen offer.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment to move.
        offer_id: The chosen offer.

    Returns:
        The confirmation page showing the old and new times and the policy.
    """
    appointment, offer = service.get_reschedule_offer(db, actor, appointment_id, offer_id)
    return render(
        request,
        "reschedule_confirm.html",
        appointment=appointment,
        offer=offer,
        policy=cutoff_message(get_clinic_config().booking_policy),
    )


@router.post("/appointments/{appointment_id}/reschedule/{offer_id}")
def reschedule(
    db: SessionDep, actor: PatientActor, appointment_id: uuid.UUID, offer_id: uuid.UUID
) -> Response:
    """Move the appointment to the chosen offer.

    Args:
        db: Request-scoped database session.
        actor: The signed-in patient.
        appointment_id: The appointment to move.
        offer_id: The chosen offer.

    Returns:
        A redirect to the new appointment's page with a confirmation banner.
    """
    try:
        _, offer = service.get_reschedule_offer(db, actor, appointment_id, offer_id)
        new = BookingService().reschedule(
            db,
            actor,
            appointment_id,
            new_doctor_id=offer.doctor_id,
            new_start_at=offer.start_at,
            idempotency_key=f"resched:{appointment_id}:{offer_id}",
            offer_id=offer.id,
        )
    except (SlotUnavailable, PatientOverlap, OfferExpired):
        return RedirectResponse(
            f"/appointments/{appointment_id}/reschedule?msg=changed", status_code=303
        )
    return RedirectResponse(f"/appointments/{new.id}?notice=rescheduled", status_code=303)


@router.get("/notices", response_class=HTMLResponse)
def notices(request: Request, db: SessionDep, actor: PatientActor) -> Response:
    """Show the patient's notices and mark them read.

    Args:
        request: The current request.
        db: Request-scoped database session.
        actor: The signed-in patient.

    Returns:
        The notices page.
    """
    views = service.list_notices(db, actor)
    request.state.unread_notices = 0
    return render(request, "notices.html", notices=views)

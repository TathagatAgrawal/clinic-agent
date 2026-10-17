"""The intake workflow: submit, clarify, confirm, escalate.

State lives in the ``intake`` row, so a page refresh or a second device resumes exactly where the
patient was. The safety engine runs on every piece of patient text before anything else.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, cast

from sqlalchemy import CursorResult, func, select, update
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.booking.errors import InvalidTransition, NotAuthorized, NotFound, PolicyViolation
from clinic_agent.booking.service import BookingService
from clinic_agent.clock import age_years, utcnow
from clinic_agent.config import ClinicConfig, get_clinic_config, get_copy
from clinic_agent.db.models import Appointment, Doctor, Intake, Patient, SlotOffer
from clinic_agent.handoff.service import create_handoff
from clinic_agent.intake.clarification import validate_question
from clinic_agent.intake.enrichment import enrich_or_raw, raw_enrichment, truncate_at_sentence
from clinic_agent.intake.errors import IntakeError
from clinic_agent.intake.schemas import IntakeForm, SummaryEdits
from clinic_agent.matching.service import MatchingService
from clinic_agent.safety.engine import (
    SafetyContext,
    SafetyEngine,
    SafetyResult,
    combine,
    get_safety_engine,
)

ACTIVE_STATUSES = ("needs_clarification", "awaiting_confirm", "confirmed", "offers_ready")
MAX_SYMPTOMS = 8
MAX_SYMPTOM_CHARS = 60
MAX_SUMMARY_CHARS = 300


def parse_symptoms(raw: str) -> list[str]:
    """Split a comma- or newline-separated symptom list and clean it.

    Args:
        raw: The raw text.

    Returns:
        Up to eight non-empty phrases of at most sixty characters each.
    """
    parts = [part.strip() for chunk in raw.splitlines() for part in chunk.split(",")]
    return [part[:MAX_SYMPTOM_CHARS] for part in parts if part][:MAX_SYMPTOMS]


class IntakeService:
    """Runs the intake workflow for a signed-in patient."""

    def __init__(
        self,
        safety: SafetyEngine | None = None,
        config: ClinicConfig | None = None,
        matcher: MatchingService | None = None,
    ) -> None:
        """Create the service.

        Args:
            safety: Safety engine; defaults to the shared one.
            config: Clinic configuration; defaults to the loaded one.
            matcher: Matching service; created on first use when omitted.
        """
        self.matcher = matcher
        self.safety = safety or get_safety_engine()
        self.config = config or get_clinic_config()

    # -- helpers -------------------------------------------------------------------------

    def _matcher(self) -> MatchingService:
        """Return the matching service, creating it on first use.

        Returns:
            The matching service.
        """
        if self.matcher is None:
            self.matcher = MatchingService()
        return self.matcher

    def _patient(self, db: Session, actor: Actor) -> Patient:
        """Load the acting patient.

        Args:
            db: Database session.
            actor: The acting user.

        Returns:
            The patient profile.

        Raises:
            NotAuthorized: If the actor is not a patient.
        """
        if not actor.is_patient or actor.patient_id is None:
            raise NotAuthorized
        patient = db.get(Patient, actor.patient_id)
        if patient is None:
            raise NotAuthorized
        return patient

    def _context(self, patient: Patient, now: datetime) -> SafetyContext:
        """Build the safety context for a patient.

        Args:
            patient: The patient.
            now: The current instant.

        Returns:
            The context carrying the patient's age.
        """
        return SafetyContext(age_years=age_years(patient.date_of_birth, now.date()))

    def followup_parent(
        self, db: Session, actor: Actor, parent_id: uuid.UUID, now: datetime | None = None
    ) -> Appointment:
        """Load the earlier visit a follow-up would be linked to, checking eligibility.

        Args:
            db: Database session.
            actor: The acting patient.
            parent_id: The earlier appointment.
            now: Override for the current time (tests).

        Returns:
            The parent appointment (own, completed, inside the follow-up window).

        Raises:
            NotFound: If the appointment does not exist or is not the patient's.
            PolicyViolation: If it is not completed or is outside the follow-up window.
        """
        now = now or utcnow()
        patient = self._patient(db, actor)
        parent = db.get(Appointment, parent_id)
        if parent is None or parent.patient_id != patient.id:
            raise NotFound("Appointment not found.")
        return BookingService().validate_followup_parent(db, parent_id, patient.id, now)

    def get(self, db: Session, actor: Actor, intake_id: uuid.UUID) -> Intake:
        """Load an intake that belongs to the acting patient.

        Args:
            db: Database session.
            actor: The acting patient.
            intake_id: The intake id.

        Returns:
            The intake.

        Raises:
            NotFound: If it does not exist or belongs to someone else.
        """
        patient = self._patient(db, actor)
        intake = db.scalar(
            select(Intake).where(Intake.id == intake_id, Intake.patient_id == patient.id)
        )
        if intake is None:
            raise NotFound("Request not found.")
        return intake

    def _ensure_notice(
        self, db: Session, actor: Actor, patient: Patient, acknowledged: bool, now: datetime
    ) -> None:
        """Require and record acknowledgement of the current AI-intake notice.

        Args:
            db: Database session.
            actor: The acting patient.
            patient: The patient.
            acknowledged: Whether the form's acknowledgement box was ticked.
            now: The current instant.

        Raises:
            IntakeError: If the notice has not been acknowledged.
        """
        version = self.config.notice_versions.ai_intake_notice
        if patient.ai_notice_version == version:
            return
        if not acknowledged:
            raise IntakeError("Please read and acknowledge the notice before continuing.")
        patient.ai_notice_version = version
        patient.ai_notice_ack_at = now
        AuditService.record(
            db,
            actor,
            actions.AI_NOTICE_ACKNOWLEDGED,
            "patient",
            patient.id,
            metadata={"notice_version": version},
        )

    def _validate_choices(
        self,
        db: Session,
        language: str | None,
        doctor_id: uuid.UUID | None,
    ) -> str | None:
        """Check the optional doctor and language choices against real data.

        Args:
            db: Database session.
            language: The chosen language code, if any.
            doctor_id: The chosen doctor, if any.

        Returns:
            The cleaned language preference (or None).

        Raises:
            IntakeError: If the doctor is unknown or inactive, or no doctor speaks the language.
        """
        if doctor_id is not None:
            doctor = db.get(Doctor, doctor_id)
            if doctor is None or not doctor.is_active:
                raise IntakeError("The doctor you chose is not available. Please choose again.")
        language = (language or "").strip().lower() or None
        if language is not None:
            known = set(db.scalars(select(func.unnest(Doctor.languages)).where(Doctor.is_active)))
            if language not in known:
                raise IntakeError("That language is not offered by our doctors.")
        return language

    def _supersede_open(self, db: Session, patient_id: uuid.UUID) -> None:
        """Mark the patient's unfinished intakes (and their open offers) superseded.

        Args:
            db: Database session.
            patient_id: The patient.
        """
        old_ids = select(Intake.id).where(
            Intake.patient_id == patient_id, Intake.status.in_(ACTIVE_STATUSES)
        )
        db.execute(
            update(SlotOffer)
            .where(SlotOffer.intake_id.in_(old_ids), SlotOffer.status == "open")
            .values(status="superseded")
        )
        db.execute(
            update(Intake)
            .where(Intake.patient_id == patient_id, Intake.status.in_(ACTIVE_STATUSES))
            .values(status="superseded")
        )

    def _wants_clarification(self, concern: str) -> bool:
        """Decide deterministically whether the text is too short to route.

        Args:
            concern: The concern text.

        Returns:
            True if the text is at most the configured number of characters or words.
        """
        policy = self.config.intake
        return (
            len(concern) <= policy.vague_text_max_chars
            or len(concern.split()) <= policy.vague_text_max_words
        )

    def escalate(
        self,
        db: Session,
        actor: Actor,
        intake: Intake,
        result: SafetyResult,
        *,
        reason: str | None = None,
        now: datetime | None = None,
    ) -> Intake:
        """Stop routine scheduling for an intake and hand it to staff.

        Args:
            db: Database session.
            actor: The acting patient.
            intake: The intake to escalate.
            result: The safety result that triggered it (use a ``routine`` result for a
                patient-requested handoff).
            reason: Handoff reason; derived from the disposition when omitted.
            now: Override for the current time (tests).

        Returns:
            The escalated intake.
        """
        now = now or utcnow()
        if result.disposition != "routine":
            intake.safety_disposition = result.disposition
            intake.safety_rule_ids = sorted({*intake.safety_rule_ids, *result.rule_ids})
        intake.status = "escalated"
        intake.last_activity_at = now
        reason = reason or ("urgent_flag" if result.disposition == "urgent" else "review_flag")
        create_handoff(db, actor, patient_id=intake.patient_id, intake_id=intake.id, reason=reason)
        AuditService.record(
            db,
            actor,
            actions.SAFETY_ESCALATED,
            "intake",
            intake.id,
            metadata={"disposition": result.disposition, "rule_ids": result.rule_ids},
        )
        return intake

    # -- workflow ------------------------------------------------------------------------

    def submit(
        self, db: Session, actor: Actor, form: IntakeForm, now: datetime | None = None
    ) -> Intake:
        """Validate and store a submitted booking form, running the safety gate first.

        Args:
            db: Database session.
            actor: The acting patient.
            form: The submitted form.
            now: Override for the current time (tests).

        Returns:
            The new intake: ``escalated`` for red flags, ``needs_clarification`` for very short
            descriptions, otherwise ``awaiting_confirm``.

        Raises:
            NotAuthorized: If the actor is not a patient.
            PolicyViolation: If the patient submitted too many requests recently.
            IntakeError: If the form data is invalid or the notice was not acknowledged.
        """
        now = now or utcnow()
        policy = self.config.intake
        patient = self._patient(db, actor)

        recent = db.scalar(
            select(func.count())
            .select_from(Intake)
            .where(Intake.patient_id == patient.id, Intake.created_at > now - timedelta(hours=1))
        )
        if (recent or 0) >= policy.submissions_per_hour:
            raise PolicyViolation(
                "rate_limited",
                "You have sent several requests in the last hour. Please wait a little, or "
                "contact the clinic.",
            )
        self._ensure_notice(db, actor, patient, form.notice_ack, now)
        if form.kind == "followup":
            if form.parent_appointment_id is None:
                raise IntakeError("Please start a follow-up from one of your completed visits.")
            self.followup_parent(db, actor, form.parent_appointment_id, now)
        else:
            form = form.model_copy(update={"parent_appointment_id": None})

        concern = form.concern.strip()
        if len(concern) < policy.concern_min_chars:
            raise IntakeError(
                f"Please describe your concern in at least {policy.concern_min_chars} characters."
            )
        if len(concern) > policy.concern_max_chars:
            raise IntakeError(
                f"Please keep your description under {policy.concern_max_chars} characters."
            )
        language = self._validate_choices(db, form.language_preference, form.requested_doctor_id)

        self._supersede_open(db, patient.id)
        result = self.safety.evaluate(concern, self._context(patient, now))
        escalated = result.disposition != "routine"
        if escalated:
            enrichment = raw_enrichment(concern)  # red-flag text is never sent to the LLM
        else:
            enrichment = enrich_or_raw(concern, allow_clarification=form.kind == "new")
            if enrichment.red_flag_hint:
                result = combine(
                    result,
                    SafetyResult(
                        disposition="review", rule_ids=["llm_hint"], guidance_key="review_default"
                    ),
                )
                escalated = True
        question, question_source = None, None
        if not escalated and form.kind == "new":
            llm_question = (
                validate_question(enrichment.clarification_question)
                if enrichment.needs_clarification
                else None
            )
            if llm_question:
                question, question_source = llm_question, "llm"
            elif enrichment.needs_clarification or self._wants_clarification(concern):
                question = get_copy().messages["clarification_fixed_question"]
                question_source = "fixed"
        wants_question = question is not None

        intake = Intake(
            id=uuid.uuid4(),
            patient_id=patient.id,
            kind=form.kind,
            parent_appointment_id=form.parent_appointment_id,
            status="needs_clarification" if wants_question else "awaiting_confirm",
            patient_wording=concern,
            duration_bucket=form.duration_bucket,
            severity=form.severity,
            time_preferences=form.time_preferences.model_dump(mode="json"),
            language_preference=language,
            requested_doctor_id=form.requested_doctor_id,
            concern_summary=enrichment.summary,
            symptoms=enrichment.symptoms,
            enrichment_source=enrichment.source,
            extraction_confidence=enrichment.confidence,
            llm_calls=enrichment.llm_calls,
            enrichment_prompt=enrichment.prompt_ref,
            enrichment_prompt_hash=enrichment.prompt_hash,
            enrichment_model=enrichment.model,
            safety_disposition=result.disposition,
            safety_rule_ids=result.rule_ids,
            llm_red_flag_hint=enrichment.red_flag_hint,
            last_activity_at=now,
        )
        if wants_question:
            intake.clarification_question = question
            intake.clarification_source = question_source
        db.add(intake)
        db.flush()
        AuditService.record(
            db,
            actor,
            actions.INTAKE_SUBMITTED,
            "intake",
            intake.id,
            metadata={
                "kind": form.kind,
                "enrichment_source": enrichment.source,
                "has_doctor_preference": form.requested_doctor_id is not None,
            },
        )
        if escalated:
            self.escalate(db, actor, intake, result, now=now)
        return intake

    def answer_clarification(
        self,
        db: Session,
        actor: Actor,
        intake_id: uuid.UUID,
        answer: str | None,
        *,
        skip: bool = False,
        now: datetime | None = None,
    ) -> Intake:
        """Record the patient's answer to the clarification question, or their decision to skip.

        Args:
            db: Database session.
            actor: The acting patient.
            intake_id: The intake.
            answer: The patient's answer text.
            skip: Whether the patient chose to skip the question.
            now: Override for the current time (tests).

        Returns:
            The intake, now ``awaiting_confirm`` (or ``escalated`` if the answer raised a flag).

        Raises:
            NotFound: If the intake is not the patient's.
            InvalidTransition: If the intake is not waiting for an answer.
        """
        now = now or utcnow()
        intake = self.get(db, actor, intake_id)
        if intake.status != "needs_clarification":
            raise InvalidTransition("This request is not waiting for an answer.")
        patient = self._patient(db, actor)
        text = (answer or "").strip()[: self.config.intake.clarification_answer_max_chars]
        intake.last_activity_at = now
        if skip or not text:
            intake.clarification_skipped = True
            intake.status = "awaiting_confirm"
            return intake
        intake.clarification_answer = text
        result = self.safety.evaluate(text, self._context(patient, now))
        AuditService.record(db, actor, actions.INTAKE_CLARIFIED, "intake", intake.id)
        if result.disposition != "routine":
            return self.escalate(db, actor, intake, result, now=now)
        enrichment = enrich_or_raw(
            intake.patient_wording,
            clarification_question=intake.clarification_question,
            clarification_answer=text,
            allow_clarification=False,
        )
        intake.llm_calls += enrichment.llm_calls
        if enrichment.red_flag_hint:
            intake.llm_red_flag_hint = True
            hint = SafetyResult(
                disposition="review", rule_ids=["llm_hint"], guidance_key="review_default"
            )
            return self.escalate(db, actor, intake, hint, now=now)
        if enrichment.source == "llm":
            intake.concern_summary = enrichment.summary
            intake.symptoms = enrichment.symptoms or intake.symptoms
            intake.enrichment_source = "llm"
            intake.extraction_confidence = enrichment.confidence
            intake.enrichment_prompt = enrichment.prompt_ref
            intake.enrichment_prompt_hash = enrichment.prompt_hash
            intake.enrichment_model = enrichment.model
        elif intake.enrichment_source == "llm":
            # The second call failed: keep the first-pass summary and append the answer.
            intake.concern_summary = truncate_at_sentence(
                f"{intake.concern_summary.rstrip('. ')}. {text}"
            )
        else:
            intake.concern_summary = enrichment.summary
        intake.status = "awaiting_confirm"
        return intake

    def confirm_summary(
        self,
        db: Session,
        actor: Actor,
        intake_id: uuid.UUID,
        edits: SummaryEdits,
        now: datetime | None = None,
    ) -> Intake:
        """Apply the patient's edits, re-run the safety gate and confirm the summary.

        Args:
            db: Database session.
            actor: The acting patient.
            intake_id: The intake.
            edits: The (possibly edited) summary fields.
            now: Override for the current time (tests).

        Returns:
            The intake: ``confirmed``, or ``escalated`` if the edited text raised a flag.

        Raises:
            NotFound: If the intake is not the patient's.
            InvalidTransition: If the intake is not awaiting confirmation.
            IntakeError: If the summary is empty or too long, or a choice is invalid.
        """
        now = now or utcnow()
        intake = self.get(db, actor, intake_id)
        if intake.status != "awaiting_confirm":
            raise InvalidTransition("This request cannot be confirmed right now.")
        patient = self._patient(db, actor)
        summary = edits.concern_summary.strip()
        if not summary:
            raise IntakeError("The summary cannot be empty.")
        if len(summary) > MAX_SUMMARY_CHARS:
            raise IntakeError(f"Please keep the summary under {MAX_SUMMARY_CHARS} characters.")
        language = self._validate_choices(db, edits.language_preference, edits.requested_doctor_id)
        symptoms = [s.strip()[:MAX_SYMPTOM_CHARS] for s in edits.symptoms if s.strip()][
            :MAX_SYMPTOMS
        ]

        context = self._context(patient, now)
        result = combine(
            self.safety.evaluate(summary, context),
            *(self.safety.evaluate(symptom, context) for symptom in symptoms),
        )
        intake.concern_summary = summary
        intake.symptoms = symptoms
        intake.duration_bucket = edits.duration_bucket
        intake.severity = edits.severity
        intake.time_preferences = edits.time_preferences.model_dump(mode="json")
        intake.language_preference = language
        intake.requested_doctor_id = edits.requested_doctor_id
        intake.last_activity_at = now
        if result.disposition != "routine":
            return self.escalate(db, actor, intake, result, now=now)
        intake.status = "confirmed"
        intake.confirmed_at = now
        AuditService.record(db, actor, actions.INTAKE_CONFIRMED, "intake", intake.id)
        self._matcher().match(db, actor, intake, now=now)
        return intake

    def request_human(
        self, db: Session, actor: Actor, intake_id: uuid.UUID, now: datetime | None = None
    ) -> Intake:
        """Hand the intake to reception at the patient's request.

        Args:
            db: Database session.
            actor: The acting patient.
            intake_id: The intake.
            now: Override for the current time (tests).

        Returns:
            The escalated intake.

        Raises:
            NotFound: If the intake is not the patient's.
            InvalidTransition: If the intake is already finished.
        """
        intake = self.get(db, actor, intake_id)
        if intake.status not in ACTIVE_STATUSES and intake.status != "escalated":
            raise InvalidTransition("This request is already finished.")
        if intake.status == "escalated":
            return intake
        return self.escalate(
            db,
            actor,
            intake,
            SafetyResult(),
            reason="patient_requested",
            now=now,
        )

    def abandon_idle(self, db: Session, now: datetime | None = None) -> int:
        """Mark unfinished intakes with no activity for the configured time as abandoned.

        Args:
            db: Database session.
            now: Override for the current time (tests).

        Returns:
            The number of intakes marked abandoned.
        """
        now = now or utcnow()
        cutoff = now - timedelta(hours=self.config.intake.abandon_after_hours)
        result = db.execute(
            update(Intake)
            .where(Intake.status.in_(ACTIVE_STATUSES), Intake.last_activity_at < cutoff)
            .values(status="abandoned")
        )
        return cast(CursorResult[Any], result).rowcount or 0

"""The matching service: from a confirmed intake to up to three persisted slot offers.

Order of decisions: hard filters (active, visit mode, age, appointment type, availability) first;
semantic similarity chooses the specialty only when it is clearly better than General Medicine;
doctors are ranked by an explicit weighted score; a requested or previous doctor is placed first
when eligible and available; slots are chosen for diversity. Every run is recorded in a routing
decision with scores and reason codes (never symptom text).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import structlog
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.clock import age_years, utcnow
from clinic_agent.config import (
    REPO_ROOT,
    ClinicConfig,
    RoutingPolicy,
    get_clinic_config,
    get_routing_policy,
)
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
from clinic_agent.handoff.service import create_handoff
from clinic_agent.llm import get_llm_client
from clinic_agent.matching.classifier import (
    OUT_OF_SCOPE,
    choose_specialties_classifier,
    get_router_model,
    score_specialties_classifier,
)
from clinic_agent.matching.embeddings import Embedder, get_embedder
from clinic_agent.matching.index import SpecialtyEntry, get_index
from clinic_agent.matching.ranker import DoctorCandidate, ScoredDoctor, rank_doctors
from clinic_agent.matching.rerank import RerankInfo, maybe_rerank
from clinic_agent.matching.selector import SelectedSlot, matches_preferences, select_offers
from clinic_agent.matching.specialty import (
    SpecialtyDecision,
    SpecialtyScore,
    choose_specialties,
    score_specialties,
)
from clinic_agent.scheduling.offers import OfferDraft, live_offers, persist_offers
from clinic_agent.scheduling.slots import Slot, SlotService

log = structlog.get_logger(__name__)


@dataclass
class MatchResult:
    """The outcome of a matching run.

    Attributes:
        outcome: ``matched``, ``default_specialty`` or ``no_slots``.
        offers: The stored offers (empty for ``no_slots``).
        decision: The recorded routing decision.
    """

    outcome: str
    offers: list[SlotOffer]
    decision: RoutingDecision


def _plain_entries(db: Session) -> list[SpecialtyEntry]:
    """Load specialties without vectors, for use when embeddings are unavailable.

    Args:
        db: Database session.

    Returns:
        Specialty entries with empty example-phrase arrays.
    """
    return [
        SpecialtyEntry(
            id=s.id,
            code=s.code,
            name=s.name,
            description=s.description,
            min_age=s.min_age,
            max_age=s.max_age,
            preferred_min_age=s.preferred_min_age,
            preferred_max_age=s.preferred_max_age,
            is_default=s.is_default,
            exemplars=np.zeros((0, 0), dtype=np.float32),
        )
        for s in db.scalars(select(Specialty).order_by(Specialty.code))
    ]


def build_query_text(summary: str, symptoms: list[str]) -> str:
    """Build the text embedded for matching from a summary and symptom phrases.

    Args:
        summary: The neutral summary, or the patient's own words on the raw path.
        symptoms: Symptom phrases (may be empty).

    Returns:
        The summary, followed by ``; `` and the comma-joined symptoms when there are any.
    """
    return summary + ("; " + ", ".join(symptoms) if symptoms else "")


class MatchingService:
    """Finds a suitable doctor and real slots for a confirmed intake."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        slots: SlotService | None = None,
        policy: RoutingPolicy | None = None,
        config: ClinicConfig | None = None,
    ) -> None:
        """Create the service.

        Args:
            embedder: Embedder; defaults to the shared local one.
            slots: Slot service; defaults to the configured one.
            policy: Routing policy; defaults to the loaded one.
            config: Clinic configuration; defaults to the loaded one.
        """
        self.embedder = embedder or get_embedder()
        self.slots = slots or SlotService()
        self.policy = policy or get_routing_policy()
        self.config = config or get_clinic_config()

    # -- steps ---------------------------------------------------------------------------

    def _specialty_scores(
        self, db: Session, query_text: str, age: float
    ) -> tuple[list[SpecialtyScore], bool]:
        """Score specialties semantically, falling back to unscored entries on any failure.

        Args:
            db: Database session.
            query_text: The concern text to embed.
            age: The patient's age in years.

        Returns:
            The scores and whether semantic scoring worked.
        """
        thresholds = self.policy.specialty
        try:
            index = get_index(db, self.embedder)
            query = self.embedder.embed_query(query_text)
            return score_specialties(query, index.specialties, age, thresholds), True
        except Exception:  # embeddings are an enhancement; matching must still produce offers
            log.exception("matching.embeddings_unavailable")
            entries = _plain_entries(db)
            scores = [
                SpecialtyScore(entry, 0.0, 0.0, entry.min_age <= int(age) <= entry.max_age)
                for entry in entries
            ]
            return scores, False

    def _classify_specialty(
        self, db: Session, query_text: str, age: float
    ) -> tuple[list[SpecialtyScore], SpecialtyDecision, float] | None:
        """Choose the specialty with the trained classifier, if the policy selects it.

        Args:
            db: Database session.
            query_text: The concern text to embed.
            age: The patient's age in years.

        Returns:
            ``(scores, decision, out_of_scope probability)``, or None when the policy uses the
            similarity router or the classifier cannot be used (then the caller falls back).
        """
        router = self.policy.router
        if router.kind != "classifier":
            return None
        try:
            index = get_index(db, self.embedder)
            model = get_router_model(
                router.artifact,
                self.embedder.model_name,
                {entry.code for entry in index.specialties},
                REPO_ROOT,
            )
            if model is None:
                return None
            probabilities = model.probabilities(self.embedder.embed_query(query_text), age)
        except Exception:  # the classifier is an enhancement; matching must still work
            log.exception("matching.classifier_unavailable")
            return None
        scores = score_specialties_classifier(probabilities, index.specialties, age)
        out_of_scope = probabilities.get(OUT_OF_SCOPE, 0.0)
        decision = choose_specialties_classifier(
            scores, out_of_scope, p_min=router.p_min, delta_include=router.delta_include
        )
        return scores, decision, out_of_scope

    def _doctor_focus(self, db: Session, query_text: str) -> dict[uuid.UUID, float]:
        """Compute cosine similarity between the concern and every doctor's focus profile.

        Args:
            db: Database session.
            query_text: The concern text to embed.

        Returns:
            Doctor id to cosine similarity (empty if embeddings are unavailable).
        """
        try:
            index = get_index(db, self.embedder)
            query = self.embedder.embed_query(query_text)
            return {doc_id: float(vec @ query) for doc_id, vec in index.doctor_focus.items()}
        except Exception:
            return {}

    def _booked_minutes(self, db: Session, doctor_ids: list[uuid.UUID], now: datetime) -> dict:
        """Sum each doctor's confirmed appointment minutes over the next seven days.

        Args:
            db: Database session.
            doctor_ids: Doctors to look up.
            now: The current instant.

        Returns:
            Doctor id to booked minutes (missing means zero).
        """
        rows = db.execute(
            select(
                Appointment.doctor_id,
                func.sum(func.extract("epoch", Appointment.end_at - Appointment.start_at) / 60),
            )
            .where(
                Appointment.doctor_id.in_(doctor_ids),
                Appointment.status == "confirmed",
                Appointment.start_at >= now,
                Appointment.start_at < now + timedelta(days=7),
            )
            .group_by(Appointment.doctor_id)
        ).all()
        return {doctor_id: float(minutes or 0) for doctor_id, minutes in rows}

    def _find_slots(
        self,
        db: Session,
        doctor_ids: list[uuid.UUID],
        appointment_type: AppointmentType,
        now: datetime,
        exclude: set[tuple[uuid.UUID, datetime]],
        *,
        widen: bool,
        patient_id: uuid.UUID,
    ) -> dict[uuid.UUID, list[Slot]]:
        """Find slots over the initial window, widening to the full horizon if too few exist.

        Args:
            db: Database session.
            doctor_ids: Doctors to search.
            appointment_type: The appointment type.
            now: The current instant.
            exclude: ``(doctor_id, start)`` pairs not to offer (already shown).
            widen: Search the full horizon immediately.
            patient_id: The patient, so times clashing with their own visits are never offered.

        Returns:
            Slots per doctor id.
        """
        sched = self.config.scheduling

        def search(days: int) -> dict[uuid.UUID, list[Slot]]:
            """Search a window of the given length and drop excluded slots.

            Args:
                days: Window length in days.

            Returns:
                Slots per doctor id.
            """
            found = self.slots.find_slots(
                db,
                doctor_ids,
                appointment_type,
                now,
                now + timedelta(days=days),
                now,
                patient_id=patient_id,
            )
            return {
                doctor_id: [s for s in slots if (doctor_id, s.start_at) not in exclude]
                for doctor_id, slots in found.items()
            }

        found = search(sched.horizon_days if widen else sched.initial_search_days)
        if not widen and sum(len(v) for v in found.values()) < sched.max_offers:
            found = search(sched.horizon_days)
        return found

    # -- public API ----------------------------------------------------------------------

    def match(
        self,
        db: Session,
        actor: Actor,
        intake: Intake,
        *,
        exclude: set[tuple[uuid.UUID, datetime]] | None = None,
        widen: bool = False,
        now: datetime | None = None,
    ) -> MatchResult:
        """Run matching for a confirmed intake and store the resulting offers.

        Sets the intake to ``offers_ready``, or to ``escalated`` with a handoff request when no
        slots exist.

        Args:
            db: Database session (the caller commits).
            actor: The acting patient.
            intake: The confirmed intake.
            exclude: ``(doctor_id, start)`` pairs not to offer.
            widen: Search the full booking horizon immediately.
            now: Override for the current time (tests).

        Returns:
            The match result.
        """
        now = now or utcnow()
        exclude = exclude or set()
        patient = db.get(Patient, intake.patient_id)
        assert patient is not None
        age = age_years(patient.date_of_birth, now.date())
        followup = intake.kind == "followup"
        appointment_type = db.scalar(
            select(AppointmentType).where(AppointmentType.is_followup.is_(followup))
        )
        assert appointment_type is not None
        query_text = build_query_text(intake.concern_summary, list(intake.symptoms))
        prefs = intake.time_preferences or {}

        classified = self._classify_specialty(db, query_text, age)
        if classified is not None:
            scores, decision, out_of_scope = classified
            semantic_ok = True
        else:
            scores, semantic_ok = self._specialty_scores(db, query_text, age)
            decision = choose_specialties(scores, self.policy.specialty)
            out_of_scope = None
        rerank_info: RerankInfo | None = None
        if classified is None and intake.kind != "followup" and semantic_ok:
            decision, rerank_info = maybe_rerank(
                scores,
                decision,
                thresholds=self.policy.specialty,
                rerank_policy=self.policy.rerank,
                concern_summary=intake.concern_summary,
                symptoms=list(intake.symptoms),
                client=get_llm_client(),
            )
        reason_codes = list(decision.reason_codes)
        if self.policy.router.kind == "classifier" and classified is None:
            reason_codes.append("CLASSIFIER_UNAVAILABLE")
        if not semantic_ok:
            reason_codes.append("MATCHING_UNAVAILABLE")

        parent = db.get(Appointment, intake.parent_appointment_id) if followup else None
        preferred_id: uuid.UUID | None = intake.requested_doctor_id
        preferred_code = "REQUESTED_DOCTOR"
        if followup and parent is not None:
            if preferred_id is None:
                preferred_id, preferred_code = parent.doctor_id, "PREVIOUS_DOCTOR"
            parent_specialties = set(
                db.scalars(
                    select(DoctorSpecialty.specialty_id).where(
                        DoctorSpecialty.doctor_id == parent.doctor_id
                    )
                )
            )
            same = [s for s in scores if s.entry.id in parent_specialties and s.eligible]
            if same:
                decision = SpecialtyDecision(same, "matched", ["FOLLOWUP_SAME_SPECIALTY"])
                reason_codes = list(decision.reason_codes)

        by_specialty = {score.entry.id: score for score in scores}
        selected_ids = [score.entry.id for score in decision.selected]

        pool: dict[uuid.UUID, tuple[Doctor, float]] = {}
        rows = db.execute(
            select(Doctor, DoctorSpecialty.specialty_id)
            .join(DoctorSpecialty, DoctorSpecialty.doctor_id == Doctor.id)
            .where(
                Doctor.is_active.is_(True),
                Doctor.visit_modes.contains(["in_person"]),
                DoctorSpecialty.specialty_id.in_(selected_ids),
            )
        ).all()
        for doctor, specialty_id in rows:
            spec_score = by_specialty[specialty_id].boosted
            if doctor.id not in pool or spec_score > pool[doctor.id][1]:
                pool[doctor.id] = (doctor, spec_score)
        if preferred_id is not None and preferred_id not in pool:
            doctor = db.get(Doctor, preferred_id)
            if doctor is not None and doctor.is_active and "in_person" in doctor.visit_modes:
                doctor_specialties = [
                    by_specialty[s]
                    for s in db.scalars(
                        select(DoctorSpecialty.specialty_id).where(
                            DoctorSpecialty.doctor_id == doctor.id
                        )
                    )
                    if s in by_specialty
                ]
                if any(score.eligible for score in doctor_specialties):
                    pool[doctor.id] = (
                        doctor,
                        max((score.boosted for score in doctor_specialties), default=0.0),
                    )

        found = self._find_slots(
            db,
            list(pool),
            appointment_type,
            now,
            exclude,
            widen=widen,
            patient_id=intake.patient_id,
        )
        with_slots = {d: pool[d] for d in pool if found.get(d)}
        if preferred_id is not None and preferred_id not in with_slots:
            reason_codes.append("PREFERRED_DOCTOR_NO_SLOTS")
        elif preferred_id is not None:
            reason_codes.append(preferred_code)

        focus = self._doctor_focus(db, query_text)
        booked = self._booked_minutes(db, list(with_slots), now)
        candidates = [
            DoctorCandidate(
                doctor=doctor,
                spec_score=spec_score,
                focus_cosine=focus.get(doctor.id),
                first_slot=found[doctor.id][0].start_at,
                booked_minutes=booked.get(doctor.id, 0.0),
                preferred=doctor.id == preferred_id,
            )
            for doctor, spec_score in with_slots.values()
        ]
        horizon_hours = self.config.scheduling.horizon_days * 24
        ranked = rank_doctors(
            candidates, self.policy.doctor_weights, now, horizon_hours, intake.language_preference
        )
        chosen = select_offers(
            ranked,
            found,
            prefs,
            now=now,
            horizon_hours=horizon_hours,
            tz=self.slots.tz,
            scheduling=self.config.scheduling,
            selection=self.policy.slots,
        )

        outcome = decision.outcome if chosen else "no_slots"
        if chosen and prefs and not any(c.matches_preferences for c in chosen):
            reason_codes.append("OUTSIDE_PREFERRED_TIMES")
        routing = RoutingDecision(
            intake_id=intake.id,
            policy_version=self.policy.version,
            embedding_model=self.embedder.model_name if semantic_ok else None,
            outcome=outcome,
            reason_codes=reason_codes,
            specialty_scores={
                **{
                    score.entry.code: {
                        "raw": round(score.raw, 4),
                        "boosted": round(score.boosted, 4),
                        "eligible": score.eligible,
                    }
                    for score in scores
                },
                **(
                    {OUT_OF_SCOPE: {"raw": round(out_of_scope, 4), "eligible": True}}
                    if out_of_scope is not None
                    else {}
                ),
            },
            doctor_scores={
                str(s.candidate.doctor.id): {k: round(v, 4) for k, v in s.components.items()}
                for s in ranked
            },
            rerank=rerank_info.to_json() if rerank_info else None,
            patient_age_band="child" if age < 18 else "adult",
        )
        db.add(routing)
        db.flush()
        AuditService.record(
            db,
            actor,
            actions.ROUTING_DECIDED,
            "intake",
            intake.id,
            metadata={
                "outcome": outcome,
                "reason_codes": reason_codes,
                "specialties": [score.entry.code for score in decision.selected],
            },
        )

        intake.last_activity_at = now
        if not chosen:
            intake.status = "escalated"
            create_handoff(
                db,
                actor,
                patient_id=intake.patient_id,
                intake_id=intake.id,
                reason="followup_no_slots" if followup else "no_slots",
            )
            return MatchResult("no_slots", [], routing)

        drafts = [
            OfferDraft(
                doctor_id=item.slot.doctor_id,
                appointment_type_id=appointment_type.id,
                start_at=item.slot.start_at,
                reason_text=self._reason_text(
                    item, decision, reason_codes, preferred_id, found, db
                ),
            )
            for item in chosen
        ]
        offers = persist_offers(
            db,
            patient_id=intake.patient_id,
            drafts=drafts,
            now=now,
            ttl_minutes=self.config.scheduling.offer_ttl_minutes,
            intake_id=intake.id,
            routing_decision_id=routing.id,
        )
        intake.status = "offers_ready"
        AuditService.record(
            db, actor, actions.OFFER_CREATED, "intake", intake.id, metadata={"count": len(offers)}
        )
        return MatchResult(outcome, offers, routing)

    def _reason_text(
        self,
        item: SelectedSlot,
        decision: SpecialtyDecision,
        reason_codes: list[str],
        preferred_id: uuid.UUID | None,
        found: dict[uuid.UUID, list[Slot]],
        db: Session,
    ) -> str:
        """Compose the plain-language reason shown with an offer.

        Args:
            item: The chosen slot.
            decision: The specialty decision.
            reason_codes: Reason codes of the whole run.
            preferred_id: The preferred doctor's id, if any.
            found: All candidate slots per doctor (to detect the earliest opening).
            db: Database session.

        Returns:
            A short sentence or two for the patient.
        """
        doctor_id = item.slot.doctor_id
        parts: list[str] = []
        if doctor_id == preferred_id:
            parts.append(
                "Your previous doctor."
                if "PREVIOUS_DOCTOR" in reason_codes
                else "The doctor you asked for."
            )
        doctor_specialty_ids = set(
            db.scalars(
                select(DoctorSpecialty.specialty_id).where(DoctorSpecialty.doctor_id == doctor_id)
            )
        )
        names = [s.entry.name for s in decision.selected if s.entry.id in doctor_specialty_ids]
        specialty = names[0] if names else decision.selected[0].entry.name
        if decision.outcome in ("matched", "matched_reranked"):
            parts.append(f"{specialty}: matches what you described.")
        else:
            parts.append(f"{specialty}: a good place to start; they can refer you on if needed.")
        earliest = min(s[0].start_at for s in found.values() if s)
        if item.slot.start_at == earliest:
            parts.append("Earliest opening.")
        if not item.matches_preferences:
            parts.append("Outside your preferred times.")
        return " ".join(parts)

    def more_times(
        self, db: Session, actor: Actor, intake: Intake, now: datetime | None = None
    ) -> MatchResult:
        """Find different times than any offered before, searching the whole booking horizon.

        Args:
            db: Database session.
            actor: The acting patient.
            intake: The intake with offers.
            now: Override for the current time (tests).

        Returns:
            The new match result.
        """
        shown = {
            (offer.doctor_id, offer.start_at)
            for offer in db.scalars(select(SlotOffer).where(SlotOffer.intake_id == intake.id))
        }
        return self.match(db, actor, intake, exclude=shown, widen=True, now=now)

    def refresh_if_expired(
        self, db: Session, actor: Actor, intake: Intake, now: datetime | None = None
    ) -> bool:
        """Regenerate offers when none of the open offers is still valid.

        An offer is invalid if it expired, was used, or now clashes with another of the patient's
        confirmed visits.

        Args:
            db: Database session.
            actor: The acting patient.
            intake: The intake in ``offers_ready``.
            now: Override for the current time (tests).

        Returns:
            True if offers were regenerated.
        """
        now = now or utcnow()
        live = live_offers(db, patient_id=intake.patient_id, intake_id=intake.id, now=now)
        if live:
            return False
        self.match(db, actor, intake, now=now)
        return True


__all__ = ["MatchResult", "MatchingService", "ScoredDoctor", "matches_preferences"]

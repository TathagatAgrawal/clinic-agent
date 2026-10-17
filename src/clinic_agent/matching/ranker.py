"""Doctor scoring within the chosen specialties: a transparent weighted sum."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from clinic_agent.config import DoctorWeights
from clinic_agent.db.models import Doctor

PREFERRED_BONUS = 10.0


@dataclass
class DoctorCandidate:
    """A doctor with the inputs needed to score them.

    Attributes:
        doctor: The doctor.
        spec_score: Similarity of the doctor's best matching selected specialty.
        focus_cosine: Cosine between the concern and the doctor's focus profile, if embedded.
        first_slot: Start of the doctor's earliest suitable slot.
        booked_minutes: Booked minutes in the next seven days (workload).
        preferred: Whether the patient asked for this doctor, or it is the follow-up's doctor.
    """

    doctor: Doctor
    spec_score: float
    focus_cosine: float | None
    first_slot: datetime
    booked_minutes: float
    preferred: bool = False


@dataclass
class ScoredDoctor:
    """A scored doctor.

    Attributes:
        candidate: The scored candidate.
        total: The weighted score (a preferred doctor gets a large bonus so they sort first).
        components: The individual score components, recorded for explainability.
    """

    candidate: DoctorCandidate
    total: float
    components: dict[str, float]


def rank_doctors(
    candidates: list[DoctorCandidate],
    weights: DoctorWeights,
    now: datetime,
    horizon_hours: float,
    language_preference: str | None,
) -> list[ScoredDoctor]:
    """Score and order doctors, best first.

    Focus similarity is rescaled within the pool so differences between doctors matter even though
    raw cosines are compressed. Years of experience and other prestige signals are never used.

    Args:
        candidates: Doctors with slots in the window.
        weights: The ranking weights from the routing policy.
        now: The current instant.
        horizon_hours: Length of the booking horizon, for the earliness score.
        language_preference: The patient's preferred language, if any.

    Returns:
        Scored doctors sorted by total score descending (ties broken by earliest slot).
    """
    focus_values = [c.focus_cosine for c in candidates if c.focus_cosine is not None]
    low, high = (min(focus_values), max(focus_values)) if focus_values else (0.0, 0.0)
    max_booked = max((c.booked_minutes for c in candidates), default=0.0)
    scored = []
    for candidate in candidates:
        if candidate.focus_cosine is None or high - low < 1e-9:
            focus = 0.5
        else:
            focus = (candidate.focus_cosine - low) / (high - low)
        hours = max((candidate.first_slot - now).total_seconds() / 3600, 0.0)
        early = min(max(1 - hours / horizon_hours, 0.0), 1.0)
        load = 1.0 if max_booked <= 0 else 1 - candidate.booked_minutes / max_booked
        lang = (
            1.0
            if language_preference and language_preference in candidate.doctor.languages
            else 0.0
        )
        components = {
            "spec": candidate.spec_score,
            "focus": focus,
            "early": early,
            "load": load,
            "lang": lang,
        }
        total = (
            weights.spec * components["spec"]
            + weights.focus * focus
            + weights.early * early
            + weights.load * load
            + weights.lang * lang
        )
        if candidate.preferred:
            total += PREFERRED_BONUS
        components["total"] = total
        scored.append(ScoredDoctor(candidate, total, components))
    scored.sort(key=lambda s: (-s.total, s.candidate.first_slot))
    return scored

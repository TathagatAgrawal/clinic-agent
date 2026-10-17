"""Semantic specialty scoring and the confidence-gated specialty choice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clinic_agent.config import SpecialtyThresholds
from clinic_agent.matching.index import SpecialtyEntry


@dataclass
class SpecialtyScore:
    """A specialty's similarity to the patient's concern.

    Attributes:
        entry: The specialty.
        raw: Mean of the top-k example-phrase cosine similarities.
        boosted: ``raw`` plus the age boost when the patient is in the specialty's preferred range.
        eligible: Whether the patient's age is within the specialty's eligibility range.
    """

    entry: SpecialtyEntry
    raw: float
    boosted: float
    eligible: bool


@dataclass
class SpecialtyDecision:
    """The outcome of choosing specialties.

    Attributes:
        selected: Chosen specialties, best first.
        outcome: ``matched`` for a confident specialist match, else ``default_specialty``.
        reason_codes: Codes explaining the choice.
    """

    selected: list[SpecialtyScore]
    outcome: str
    reason_codes: list[str]


def score_specialties(
    query: np.ndarray,
    specialties: list[SpecialtyEntry],
    age_years: float,
    thresholds: SpecialtyThresholds,
) -> list[SpecialtyScore]:
    """Score every specialty against the query vector.

    Args:
        query: Unit-length query vector.
        specialties: The specialties in the index.
        age_years: The patient's age in years.
        thresholds: Scoring parameters (top-k and age boost).

    Returns:
        One score per specialty, in the input order.
    """
    scores = []
    age = int(age_years)
    for entry in specialties:
        if len(entry.exemplars) == 0:
            raw = 0.0
        else:
            sims = np.sort(entry.exemplars @ query)[::-1]
            raw = float(np.mean(sims[: thresholds.exemplar_top_k]))
        preferred = (
            entry.preferred_min_age is not None
            and entry.preferred_max_age is not None
            and entry.preferred_min_age <= age <= entry.preferred_max_age
        )
        scores.append(
            SpecialtyScore(
                entry=entry,
                raw=raw,
                boosted=raw + (thresholds.age_boost if preferred else 0.0),
                eligible=entry.min_age <= age <= entry.max_age,
            )
        )
    return scores


def choose_specialties(
    scores: list[SpecialtyScore], thresholds: SpecialtyThresholds
) -> SpecialtyDecision:
    """Choose a specialist only when clearly better than General Medicine; else the default.

    Args:
        scores: Scores from :func:`score_specialties`.
        thresholds: The routing thresholds.

    Returns:
        The decision with its reason codes.

    Raises:
        ValueError: If no eligible default specialty exists.
    """
    eligible = [score for score in scores if score.eligible]
    default = next((score for score in eligible if score.entry.is_default), None)
    if default is None:
        raise ValueError("No eligible default specialty is configured")
    specialists = sorted(
        (score for score in eligible if not score.entry.is_default),
        key=lambda score: score.boosted,
        reverse=True,
    )
    best = specialists[0] if specialists else None
    if (
        best is not None
        and best.boosted >= thresholds.tau_high
        and best.boosted - default.boosted >= thresholds.margin_over_default
    ):
        close = [
            score
            for score in specialists[1:]
            if best.boosted - score.boosted <= thresholds.delta_include
        ]
        return SpecialtyDecision([best, *close][:2], "matched", ["MATCHES_SPECIALTY"])
    low = best is None or best.boosted < thresholds.tau_low
    return SpecialtyDecision(
        [default],
        "default_specialty",
        ["LOW_CONFIDENCE_DEFAULT" if low else "GENERALIST_PREFERRED"],
    )

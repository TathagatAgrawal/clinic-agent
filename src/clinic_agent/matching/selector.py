"""Choosing up to three diverse slot offers from the ranked doctors' slots."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from clinic_agent.config import SchedulingPolicy, SlotSelectionPolicy
from clinic_agent.matching.ranker import ScoredDoctor
from clinic_agent.scheduling.slots import Slot

DAY_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


@dataclass
class SelectedSlot:
    """A slot chosen as an offer.

    Attributes:
        doctor: The scored doctor offering it.
        slot: The slot.
        matches_preferences: Whether it fits the patient's stated days, times and dates.
    """

    doctor: ScoredDoctor
    slot: Slot
    matches_preferences: bool


def part_of_day(local: datetime) -> str:
    """Classify a local time as morning, afternoon or evening.

    Args:
        local: A clinic-local datetime.

    Returns:
        ``morning`` before 12:00, ``afternoon`` before 17:00, else ``evening``.
    """
    if local.hour < 12:
        return "morning"
    return "afternoon" if local.hour < 17 else "evening"


def matches_preferences(local: datetime, prefs: dict[str, Any]) -> bool:
    """Check a local slot start against the patient's time preferences.

    Args:
        local: The slot start in clinic-local time.
        prefs: The stored time preferences (days, parts of day, optional date bounds).

    Returns:
        True if every stated preference is met (empty preferences always match).
    """
    days = prefs.get("days_of_week") or []
    parts = prefs.get("parts_of_day") or []
    if days and DAY_CODES[local.weekday()] not in days:
        return False
    if parts and part_of_day(local) not in parts:
        return False
    earliest, latest = prefs.get("earliest_date"), prefs.get("latest_date")
    if earliest and local.date() < date.fromisoformat(earliest):
        return False
    return not (latest and local.date() > date.fromisoformat(latest))


def select_offers(
    ranked: list[ScoredDoctor],
    slots: dict[uuid.UUID, list[Slot]],
    prefs: dict[str, Any],
    *,
    now: datetime,
    horizon_hours: float,
    tz: ZoneInfo,
    scheduling: SchedulingPolicy,
    selection: SlotSelectionPolicy,
) -> list[SelectedSlot]:
    """Pick up to ``max_offers`` diverse slots.

    Candidates from the top doctors are scored by doctor score, preference match and earliness, then
    chosen greedily with these constraints, relaxed in order if too few are found: a new day for
    each offer, then a cap per doctor. Offers from one doctor are always separated in time.

    Args:
        ranked: Doctors ranked best first.
        slots: Bookable slots per doctor id.
        prefs: The patient's stored time preferences.
        now: The current instant.
        horizon_hours: Length of the booking horizon, for the earliness bonus.
        tz: The clinic time zone.
        scheduling: Offer-count and separation settings.
        selection: Candidate-doctor count and bonus weights.

    Returns:
        The chosen slots in chronological order.
    """
    candidates: list[tuple[float, SelectedSlot]] = []
    for scored in ranked[: selection.candidate_doctors]:
        for slot in slots.get(scored.candidate.doctor.id, []):
            local = slot.start_at.astimezone(tz)
            fits = matches_preferences(local, prefs)
            hours = max((slot.start_at - now).total_seconds() / 3600, 0.0)
            earliness = min(max(1 - hours / horizon_hours, 0.0), 1.0)
            score = (
                scored.total
                + (selection.preference_bonus if fits else 0.0)
                + selection.earliness_bonus * earliness
            )
            candidates.append((score, SelectedSlot(scored, slot, fits)))
    candidates.sort(key=lambda item: (-item[0], item[1].slot.start_at))
    separation = timedelta(minutes=scheduling.min_offer_separation_minutes)

    chosen: list[SelectedSlot] = []

    def acceptable(candidate: SelectedSlot, new_day: bool, doctor_cap: bool) -> bool:
        """Check a candidate against the current selection.

        Args:
            candidate: The candidate slot.
            new_day: Require a clinic-local day not yet used.
            doctor_cap: Enforce the per-doctor offer cap.

        Returns:
            True if the candidate may be added.
        """
        doctor_id = candidate.slot.doctor_id
        same_doctor = [c for c in chosen if c.slot.doctor_id == doctor_id]
        if doctor_cap and len(same_doctor) >= scheduling.max_offers_per_doctor:
            return False
        if any(abs(c.slot.start_at - candidate.slot.start_at) < separation for c in same_doctor):
            return False
        if new_day and any(
            c.slot.start_at.astimezone(tz).date() == candidate.slot.start_at.astimezone(tz).date()
            for c in chosen
        ):
            return False
        return True

    for new_day, doctor_cap in ((True, True), (False, True), (False, False)):
        for _, candidate in candidates:
            if len(chosen) >= scheduling.max_offers:
                break
            if candidate not in chosen and acceptable(candidate, new_day, doctor_cap):
                chosen.append(candidate)
    chosen.sort(key=lambda c: c.slot.start_at)
    return chosen

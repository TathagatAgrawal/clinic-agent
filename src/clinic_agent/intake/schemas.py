"""Typed intake inputs: the booking form and the summary edits."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

DurationBucket = Literal["today", "1-3_days", "4-7_days", "1-4_weeks", "over_a_month", "not_sure"]
Severity = Literal["mild", "moderate", "severe", "unspecified"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
PartOfDay = Literal["morning", "afternoon", "evening"]

DURATION_LABELS: dict[str, str] = {
    "today": "Started today",
    "1-3_days": "1 to 3 days",
    "4-7_days": "4 to 7 days",
    "1-4_weeks": "1 to 4 weeks",
    "over_a_month": "Over a month",
    "not_sure": "Not sure",
}
SEVERITY_LABELS: dict[str, str] = {
    "mild": "Mild",
    "moderate": "Moderate",
    "severe": "Severe",
    "unspecified": "Prefer not to say",
}
DAY_LABELS: dict[str, str] = {
    "mon": "Monday",
    "tue": "Tuesday",
    "wed": "Wednesday",
    "thu": "Thursday",
    "fri": "Friday",
    "sat": "Saturday",
    "sun": "Sunday",
}
PART_LABELS: dict[str, str] = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "evening": "Evening",
}


class TimePreferences(BaseModel):
    """When the patient prefers to be seen. Empty lists mean no preference."""

    days_of_week: list[DayOfWeek] = Field(default_factory=list)
    parts_of_day: list[PartOfDay] = Field(default_factory=list)
    earliest_date: date | None = None
    latest_date: date | None = None


class IntakeForm(BaseModel):
    """The submitted booking form."""

    kind: Literal["new", "followup"] = "new"
    parent_appointment_id: uuid.UUID | None = None
    concern: str
    duration_bucket: DurationBucket | None = None
    severity: Severity | None = None
    time_preferences: TimePreferences = Field(default_factory=TimePreferences)
    language_preference: str | None = None
    requested_doctor_id: uuid.UUID | None = None
    notice_ack: bool = False


class SummaryEdits(BaseModel):
    """The patient's edits to the generated summary, submitted when they confirm."""

    concern_summary: str
    symptoms: list[str] = Field(default_factory=list)
    duration_bucket: DurationBucket | None = None
    severity: Severity | None = None
    time_preferences: TimePreferences = Field(default_factory=TimePreferences)
    language_preference: str | None = None
    requested_doctor_id: uuid.UUID | None = None

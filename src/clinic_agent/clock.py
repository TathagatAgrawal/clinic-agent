"""Time helpers: instants are timezone-aware UTC; the clinic zone is applied at the edges."""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from clinic_agent.config import get_settings


def utcnow() -> datetime:
    """Return the current instant as a timezone-aware UTC datetime.

    Returns:
        ``datetime.now`` in UTC.
    """
    return datetime.now(UTC)


def clinic_tz() -> ZoneInfo:
    """Return the configured clinic time zone.

    Returns:
        The ``ZoneInfo`` for ``CLINIC_TIMEZONE``.
    """
    return ZoneInfo(get_settings().clinic_timezone)


def age_years(date_of_birth: date, today: date) -> float:
    """Compute a person's age in fractional years.

    Args:
        date_of_birth: Date of birth.
        today: The reference date.

    Returns:
        Age in years (365.25-day years).
    """
    return (today - date_of_birth).days / 365.25

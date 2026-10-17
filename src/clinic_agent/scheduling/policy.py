"""Booking-policy helpers shared by the booking service and the UI."""

from __future__ import annotations

from datetime import datetime, timedelta

from clinic_agent.config import BookingPolicy


def patient_change_deadline(start_at: datetime, policy: BookingPolicy) -> datetime:
    """Return the last instant a patient may cancel or reschedule on their own.

    Args:
        start_at: The appointment start.
        policy: The booking policy.

    Returns:
        ``start_at`` minus the patient change cutoff.
    """
    return start_at - timedelta(hours=policy.patient_change_cutoff_hours)


def within_patient_cutoff(start_at: datetime, now: datetime, policy: BookingPolicy) -> bool:
    """Report whether self-service changes are no longer allowed.

    Args:
        start_at: The appointment start.
        now: The current instant.
        policy: The booking policy.

    Returns:
        True if ``now`` is past the patient change deadline.
    """
    return now > patient_change_deadline(start_at, policy)


def cutoff_message(policy: BookingPolicy) -> str:
    """Describe the cancellation policy in plain language.

    Args:
        policy: The booking policy.

    Returns:
        A sentence suitable for display before a patient confirms a change.
    """
    hours = policy.patient_change_cutoff_hours
    return (
        f"You can cancel or reschedule online up to {hours} hours before your appointment. "
        "After that, please contact the clinic."
    )

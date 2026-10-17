"""Typed domain errors raised by the booking and scheduling services."""

from __future__ import annotations


class BookingError(Exception):
    """Base class of booking errors; ``str(error)`` is safe to show to users."""


class SlotUnavailable(BookingError):
    """The requested slot is no longer bookable."""

    def __init__(self, message: str = "That time is no longer available.") -> None:
        """Create the error.

        Args:
            message: User-facing explanation.
        """
        super().__init__(message)


class PatientOverlap(BookingError):
    """The patient already has a confirmed appointment overlapping that time."""

    def __init__(self) -> None:
        """Create the error with a fixed user-facing message."""
        super().__init__("You already have an appointment at that time.")


class OfferExpired(BookingError):
    """The slot offer has expired or was already used."""

    def __init__(self) -> None:
        """Create the error with a fixed user-facing message."""
        super().__init__("This offer has expired. Please choose from fresh options.")


class PolicyViolation(BookingError):
    """A booking policy rule prevents the operation.

    Attributes:
        code: Machine-readable reason, for example ``cutoff`` or ``reason_required``.
    """

    def __init__(self, code: str, message: str) -> None:
        """Create the error.

        Args:
            code: Machine-readable reason.
            message: User-facing explanation.
        """
        super().__init__(message)
        self.code = code


class InvalidTransition(BookingError):
    """The appointment's current status does not allow the requested change."""

    def __init__(
        self, message: str = "This appointment can no longer be changed that way."
    ) -> None:
        """Create the error.

        Args:
            message: User-facing explanation.
        """
        super().__init__(message)


class NotFound(BookingError):
    """The entity does not exist or is not visible to the actor."""

    def __init__(self, message: str = "Not found.") -> None:
        """Create the error.

        Args:
            message: User-facing explanation.
        """
        super().__init__(message)


class NotAuthorized(BookingError):
    """The actor may not perform this operation."""

    def __init__(self) -> None:
        """Create the error with a fixed user-facing message."""
        super().__init__("You are not allowed to do that.")


class IdempotencyConflict(BookingError):
    """An idempotency key was reused for a different request."""

    def __init__(self) -> None:
        """Create the error with a fixed user-facing message."""
        super().__init__("This request conflicts with an earlier one. Please start again.")


class ConcurrentModification(BookingError):
    """The appointment changed since the caller loaded it."""

    def __init__(self) -> None:
        """Create the error with a fixed user-facing message."""
        super().__init__("This appointment was changed by someone else. Please reload and retry.")

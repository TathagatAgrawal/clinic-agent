"""Errors raised by the intake workflow; messages are safe to show to the patient."""

from __future__ import annotations


class IntakeError(ValueError):
    """The submitted intake data is invalid or the step is not allowed."""

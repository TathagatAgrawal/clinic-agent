"""The authenticated (or system/anonymous) identity passed explicitly to services."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

STAFF_ROLES = ("staff", "admin")


@dataclass(frozen=True)
class Actor:
    """Who is performing an operation.

    Services receive an ``Actor`` explicitly and never read request globals.

    Attributes:
        user_id: The user account id, or None for system and anonymous actors.
        role: ``patient``, ``staff``, ``admin``, ``system`` or ``anonymous``.
        email: The account email, if any.
        patient_id: The patient profile id for patient actors, otherwise None.
    """

    user_id: uuid.UUID | None
    role: str
    email: str | None = None
    patient_id: uuid.UUID | None = None

    @property
    def is_patient(self) -> bool:
        """Whether this actor is a patient.

        Returns:
            True for the ``patient`` role.
        """
        return self.role == "patient"

    @property
    def is_staff(self) -> bool:
        """Whether this actor is staff or an administrator.

        Returns:
            True for the ``staff`` and ``admin`` roles.
        """
        return self.role in STAFF_ROLES

    @classmethod
    def system(cls) -> Actor:
        """Create the actor used for CLI and background operations.

        Returns:
            An actor with the ``system`` role and no user id.
        """
        return cls(user_id=None, role="system")

    @classmethod
    def anonymous(cls) -> Actor:
        """Create the actor used for unauthenticated events such as failed logins.

        Returns:
            An actor with the ``anonymous`` role and no user id.
        """
        return cls(user_id=None, role="anonymous")

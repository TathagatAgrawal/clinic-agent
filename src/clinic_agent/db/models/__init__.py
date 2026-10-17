"""ORM models. Importing this package registers every table on ``Base.metadata``."""

from clinic_agent.db.models.appointments import Appointment
from clinic_agent.db.models.directory import (
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    Doctor,
    DoctorSpecialty,
    Specialty,
    SpecialtyExemplar,
)
from clinic_agent.db.models.identity import Patient, UserAccount, UserSession
from clinic_agent.db.models.intake import Intake, RoutingDecision, SlotOffer
from clinic_agent.db.models.operations import AuditEvent, HandoffRequest, Notification

__all__ = [
    "Appointment",
    "AppointmentType",
    "AuditEvent",
    "AvailabilityException",
    "AvailabilityRule",
    "Doctor",
    "DoctorSpecialty",
    "HandoffRequest",
    "Intake",
    "Notification",
    "Patient",
    "RoutingDecision",
    "SlotOffer",
    "Specialty",
    "SpecialtyExemplar",
    "UserAccount",
    "UserSession",
]

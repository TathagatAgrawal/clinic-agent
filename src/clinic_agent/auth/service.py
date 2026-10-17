"""Account use cases: patient registration, authentication and staff account creation."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.audit import actions
from clinic_agent.audit.service import AuditService
from clinic_agent.auth.actor import Actor
from clinic_agent.auth.passwords import (
    hash_password,
    needs_rehash,
    password_problem,
    verify_password,
)
from clinic_agent.clock import utcnow
from clinic_agent.db.models import Patient, UserAccount


class RegistrationError(ValueError):
    """Raised when registration input is invalid; the message is safe to show to the user."""


def normalize_email(email: str) -> str:
    """Normalize an email address for storage and lookup.

    Args:
        email: Raw email input.

    Returns:
        The stripped, lowercased address.
    """
    return email.strip().lower()


def register_patient(
    db: Session,
    *,
    email: str,
    password: str,
    full_name: str,
    date_of_birth: date,
    phone: str,
) -> tuple[UserAccount, Patient]:
    """Create a patient account and profile.

    Args:
        db: Database session.
        email: Login email.
        password: Plaintext password, checked against the password policy.
        full_name: Patient's full name.
        date_of_birth: Patient's date of birth.
        phone: Contact phone number.

    Returns:
        The new user account and patient profile.

    Raises:
        RegistrationError: If any input is invalid or the email is already registered.
    """
    email = normalize_email(email)
    full_name = full_name.strip()
    phone = phone.strip()
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise RegistrationError("Please enter a valid email address.")
    if not full_name:
        raise RegistrationError("Please enter your full name.")
    if sum(ch.isdigit() for ch in phone) < 7:
        raise RegistrationError("Please enter a phone number we can reach you on.")
    today = utcnow().date()
    if date_of_birth >= today or (today.year - date_of_birth.year) > 120:
        raise RegistrationError("Please enter a valid date of birth.")
    problem = password_problem(password, email)
    if problem:
        raise RegistrationError(problem)
    if db.scalar(select(UserAccount.id).where(UserAccount.email == email)) is not None:
        raise RegistrationError("An account with that email already exists. Try signing in.")

    user = UserAccount(email=email, password_hash=hash_password(password), role="patient")
    db.add(user)
    db.flush()
    patient = Patient(
        user_id=user.id, full_name=full_name, date_of_birth=date_of_birth, phone=phone
    )
    db.add(patient)
    db.flush()
    actor = Actor(user_id=user.id, role="patient", email=email, patient_id=patient.id)
    AuditService.record(db, actor, actions.PATIENT_REGISTERED, "patient", patient.id)
    return user, patient


def create_staff_user(db: Session, *, email: str, password: str, role: str) -> UserAccount:
    """Create a staff or admin account (used by the CLI).

    Args:
        db: Database session.
        email: Login email.
        password: Plaintext password, checked against the password policy.
        role: ``staff`` or ``admin``.

    Returns:
        The new user account.

    Raises:
        RegistrationError: If the role, email or password is invalid, or the email exists.
    """
    if role not in ("staff", "admin"):
        raise RegistrationError("Role must be 'staff' or 'admin'.")
    email = normalize_email(email)
    problem = password_problem(password, email)
    if problem:
        raise RegistrationError(problem)
    if db.scalar(select(UserAccount.id).where(UserAccount.email == email)) is not None:
        raise RegistrationError("An account with that email already exists.")
    user = UserAccount(email=email, password_hash=hash_password(password), role=role)
    db.add(user)
    db.flush()
    AuditService.record(
        db, Actor.system(), actions.USER_CREATED, "user_account", user.id, metadata={"role": role}
    )
    return user


MAX_FAILED_LOGINS = 5
LOCKOUT = timedelta(minutes=15)


def authenticate(
    db: Session, email: str, password: str, now: datetime | None = None
) -> UserAccount | None:
    """Check credentials, locking the account after repeated failures.

    Five consecutive wrong passwords lock the account for 15 minutes. While locked, even the
    correct password is refused (the password hash is still checked, so timing does not reveal
    whether the account exists or is locked).

    Args:
        db: Database session.
        email: Login email.
        password: Plaintext password.
        now: Override for the current time (tests).

    Returns:
        The user account if the credentials are valid, the account is active and not locked,
        otherwise None.
    """
    now = now or utcnow()
    user = db.scalar(select(UserAccount).where(UserAccount.email == normalize_email(email)))
    valid = verify_password(user.password_hash if user else None, password)
    locked = user is not None and user.locked_until is not None and user.locked_until > now
    if user is None or not user.is_active:
        AuditService.record(db, Actor.anonymous(), actions.AUTH_LOGIN_FAILED, "user_account")
        return None
    if locked or not valid:
        if not locked:
            user.failed_login_count += 1
            if user.failed_login_count >= MAX_FAILED_LOGINS:
                user.locked_until = now + LOCKOUT
                user.failed_login_count = 0
                AuditService.record(
                    db, Actor.anonymous(), actions.AUTH_LOCKED, "user_account", user.id
                )
        AuditService.record(db, Actor.anonymous(), actions.AUTH_LOGIN_FAILED, "user_account")
        return None
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
    user.failed_login_count = 0
    user.locked_until = None
    user.last_login_at = now
    actor = Actor(user_id=user.id, role=user.role, email=user.email)
    AuditService.record(db, actor, actions.AUTH_LOGIN, "user_account", user.id)
    return user

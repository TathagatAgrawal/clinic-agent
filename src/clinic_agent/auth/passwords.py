"""Argon2id password hashing and the password policy."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MIN_PASSWORD_LENGTH = 10
COMMON_PASSWORDS = frozenset(
    {
        "password",
        "password1",
        "1234567890",
        "12345678910",
        "qwertyuiop",
        "iloveyou123",
        "letmein1234",
        "welcome1234",
        "administrator",
    }
)

_hasher = PasswordHasher()
# Verified against when the account does not exist, so response time does not reveal which
# emails are registered.
_DUMMY_HASH = _hasher.hash("not-a-real-password-for-timing")


def hash_password(password: str) -> str:
    """Hash a password with Argon2id.

    Args:
        password: The plaintext password.

    Returns:
        The encoded Argon2id hash.
    """
    return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """Verify a password in roughly constant time, including for unknown accounts.

    Args:
        password_hash: The stored hash, or None if the account does not exist.
        password: The plaintext password to check.

    Returns:
        True only if a hash was supplied and the password matches it.
    """
    try:
        _hasher.verify(password_hash or _DUMMY_HASH, password)
    except (VerificationError, InvalidHashError):
        return False
    return password_hash is not None


def needs_rehash(password_hash: str) -> bool:
    """Report whether a stored hash uses outdated parameters.

    Args:
        password_hash: The stored hash.

    Returns:
        True if the hash should be recomputed at next successful login.
    """
    return _hasher.check_needs_rehash(password_hash)


def password_problem(password: str, email: str) -> str | None:
    """Check a new password against the policy.

    Args:
        password: The proposed password.
        email: The account email, which the password must not equal.

    Returns:
        A human-readable problem description, or None if the password is acceptable.
    """
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    if password.lower() in COMMON_PASSWORDS or password.lower() == email.lower():
        return "That password is too easy to guess. Please choose a different one."
    return None

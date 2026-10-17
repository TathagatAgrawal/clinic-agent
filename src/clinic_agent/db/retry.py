"""Retry of transactions that PostgreSQL aborts because of deadlocks or serialization failures."""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy.exc import OperationalError

RETRYABLE_SQLSTATES = frozenset({"40001", "40P01"})  # serialization_failure, deadlock_detected


def is_retryable(error: OperationalError) -> bool:
    """Report whether a database error is a transient conflict worth retrying.

    Args:
        error: The SQLAlchemy operational error.

    Returns:
        True for deadlocks and serialization failures.
    """
    return getattr(error.orig, "sqlstate", None) in RETRYABLE_SQLSTATES


def retry_transaction[F: Callable[..., Any]](attempts: int = 3) -> Callable[[F], F]:
    """Decorate a service method ``(self, db, ...)`` so it retries on transient database conflicts.

    Each attempt runs inside a savepoint, so a failed attempt is rolled back completely (including
    its audit and outbox rows) before the next one starts. Domain errors are not retried.

    Args:
        attempts: Total number of attempts.

    Returns:
        The decorator.
    """

    def decorator(function: F) -> F:
        """Wrap the function.

        Args:
            function: The method to wrap.

        Returns:
            The wrapped method.
        """

        @functools.wraps(function)
        def wrapper(self: Any, db: Any, *args: Any, **kwargs: Any) -> Any:
            """Run the method, retrying on transient conflicts.

            Args:
                self: The service instance.
                db: The database session.
                *args: Positional arguments of the method.
                **kwargs: Keyword arguments of the method.

            Returns:
                The method's result.

            Raises:
                OperationalError: If the conflict persists after the last attempt.
            """
            for attempt in range(attempts):
                try:
                    with db.begin_nested():
                        return function(self, db, *args, **kwargs)
                except OperationalError as error:
                    if not is_retryable(error) or attempt == attempts - 1:
                        raise
                    time.sleep(0.05 * (attempt + 1) + random.random() * 0.05)
            raise AssertionError("unreachable")

        return wrapper  # type: ignore[return-value]

    return decorator

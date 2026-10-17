"""In-process request budget so the free tier's limits are respected."""

from __future__ import annotations

import threading
import time
from collections import deque

from clinic_agent.config import get_settings


class LLMBudget:
    """A sliding-window limiter for requests per minute and per day."""

    def __init__(self, per_minute: int, per_day: int) -> None:
        """Create the limiter.

        Args:
            per_minute: Maximum requests in any 60-second window.
            per_day: Maximum requests in any 24-hour window.
        """
        self.per_minute = per_minute
        self.per_day = per_day
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self, now: float | None = None) -> bool:
        """Reserve one request if the budget allows.

        Args:
            now: Override for the current monotonic-style time in seconds (tests).

        Returns:
            True if the request may be sent (and is now counted), False if the budget is spent.
        """
        now = time.time() if now is None else now
        with self._lock:
            while self._stamps and self._stamps[0] <= now - 86400:
                self._stamps.popleft()
            last_minute = sum(1 for stamp in self._stamps if stamp > now - 60)
            if len(self._stamps) >= self.per_day or last_minute >= self.per_minute:
                return False
            self._stamps.append(now)
            return True


_budget: LLMBudget | None = None


def get_budget() -> LLMBudget:
    """Return the process-wide budget built from settings.

    Returns:
        The shared :class:`LLMBudget`.
    """
    global _budget
    if _budget is None:
        settings = get_settings()
        _budget = LLMBudget(settings.llm_rpm_limit, settings.llm_rpd_limit)
    return _budget

"""A small in-process sliding-window rate limiter for abuse-prone endpoints.

State lives in memory, so limits are per process. That is adequate for a single-clinic
deployment; running several workers would need a shared store.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimited(Exception):
    """Too many requests for a key; ``retry_after`` says when to try again.

    Attributes:
        retry_after: Seconds until the oldest counted request leaves the window.
    """

    def __init__(self, retry_after: int) -> None:
        """Create the error.

        Args:
            retry_after: Seconds until another request is allowed.
        """
        super().__init__("rate limited")
        self.retry_after = retry_after


class RateLimiter:
    """Counts events per key inside a sliding window."""

    def __init__(self) -> None:
        """Create an empty limiter."""
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: int, now: float | None = None) -> None:
        """Record an event and raise if the key exceeded its limit.

        Args:
            key: What is being limited, for example ``login-ip:203.0.113.4``.
            limit: Maximum events allowed within the window.
            window_seconds: Window length in seconds.
            now: Override for the current time in seconds (tests).

        Raises:
            RateLimited: If the key already had ``limit`` events inside the window.
        """
        now = time.time() if now is None else now
        with self._lock:
            events = self._events[key]
            while events and events[0] <= now - window_seconds:
                events.popleft()
            if len(events) >= limit:
                raise RateLimited(max(1, int(events[0] + window_seconds - now)))
            events.append(now)
            if len(self._events) > 10_000:  # opportunistic cleanup of idle keys
                for stale in [k for k, v in self._events.items() if not v or v[-1] < now - 3600]:
                    del self._events[stale]

    def reset(self) -> None:
        """Forget all recorded events (used by tests)."""
        with self._lock:
            self._events.clear()


limiter = RateLimiter()

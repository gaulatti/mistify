"""Per-client limit on failed sign-ins: 10 failures per client per 10 minutes.

Client identity is the client address the ASGI server puts in the scope. The
limiter stores only that address and timestamps, never a credential.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable

FAILURE_LIMIT = 10
FAILURE_WINDOW_SECONDS = 600


class FailureLimiter:
    def __init__(
        self,
        *,
        limit: int = FAILURE_LIMIT,
        window: float = FAILURE_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._failures: dict[str, deque[float]] = {}

    def _recent(self, client: str) -> deque[float] | None:
        failures = self._failures.get(client)
        if failures is None:
            return None
        cutoff = self._clock() - self._window
        while failures and failures[0] <= cutoff:
            failures.popleft()
        if not failures:
            del self._failures[client]
            return None
        return failures

    def retry_after(self, client: str) -> int | None:
        """Seconds until the client may sign in again, or None when not limited."""

        failures = self._recent(client)
        if failures is None or len(failures) < self._limit:
            return None
        remaining = failures[0] + self._window - self._clock()
        return max(1, math.ceil(remaining))

    def record_failure(self, client: str) -> None:
        failures = self._failures.get(client)
        if failures is None:
            failures = deque(maxlen=self._limit)
            self._failures[client] = failures
        failures.append(self._clock())

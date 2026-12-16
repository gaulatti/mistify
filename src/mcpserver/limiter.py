"""Per-client limit on failed sign-ins: 10 failures per client per 10 minutes.

Client identity is the client address the ASGI server puts in the scope. The
limiter stores only that address and timestamps, never a credential.

`reserve` holds a slot while a sign-in is being decided, so concurrent attempts
cannot exceed the limit; further attempts wait for a slot. At most
MAX_TRACKED_CLIENTS addresses are kept: expired ones are dropped first, then the
one whose last failure is oldest.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from typing import Callable

FAILURE_LIMIT = 10
FAILURE_WINDOW_SECONDS = 600
MAX_TRACKED_CLIENTS = 10_000


class FailureLimiter:
    def __init__(
        self,
        *,
        limit: int = FAILURE_LIMIT,
        window: float = FAILURE_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = MAX_TRACKED_CLIENTS,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._max_clients = max_clients
        # Ordered by each client's last failure, oldest first.
        self._failures: dict[str, deque[float]] = {}
        self._in_flight: dict[str, int] = {}
        self._waiters: dict[str, list[asyncio.Future[None]]] = {}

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
        failures = self._failures.pop(client, None)
        if failures is None:
            self._prune()
            failures = deque(maxlen=self._limit)
        failures.append(self._clock())
        self._failures[client] = failures

    def _prune(self) -> None:
        """Drop expired clients, and the oldest ones when there is no room."""

        cutoff = self._clock() - self._window
        while self._failures:
            oldest = next(iter(self._failures))
            if self._failures[oldest][-1] > cutoff and len(self._failures) < self._max_clients:
                return
            del self._failures[oldest]

    async def reserve(self, client: str) -> int | None:
        """Take a slot for one attempt, or return the seconds to wait when limited.

        Every None return must be followed by one `release` call.
        """

        while True:
            retry = self.retry_after(client)
            if retry is not None:
                return retry
            busy = self._in_flight.get(client, 0)
            if len(self._failures.get(client, ())) + busy < self._limit:
                self._in_flight[client] = busy + 1
                return None
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.setdefault(client, []).append(waiter)
            await waiter

    def release(self, client: str) -> None:
        remaining = self._in_flight[client] - 1
        if remaining:
            self._in_flight[client] = remaining
        else:
            del self._in_flight[client]
        for waiter in self._waiters.pop(client, []):
            if not waiter.done():
                waiter.set_result(None)

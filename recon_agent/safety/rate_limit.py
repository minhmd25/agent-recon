"""Async token-bucket rate limiter (plan §5.4).

Rate limiting is OFF by default in experimental mode (runs flat-out); pass
``--rate-limit N`` (SafetyConfig.rate_limit_rps) to throttle to N requests per
second. This is a convenience knob for hitting real targets politely, not a
core safety guard.

The bucket fills continuously at `rps` tokens/second up to a burst capacity of
one second's worth of tokens. ``acquire()`` waits until a whole token is
available, then spends it. An ``asyncio.Lock`` serializes the check-and-spend so
concurrent crawler coroutines can share one limiter without racing.
"""

from __future__ import annotations

import asyncio


class RateLimiter:
    """Token bucket. ``rps=None`` (or <= 0) makes every call a no-op."""

    def __init__(self, rps: float | None):
        # Disabled when no positive rate is configured.
        self._enabled: bool = rps is not None and rps > 0
        self._rps: float = float(rps) if self._enabled else 0.0
        # Burst capacity = one second of tokens (min 1) so a short stall does not
        # let an unbounded backlog discharge all at once.
        self._capacity: float = max(self._rps, 1.0)
        # Start full so the first request is not delayed.
        self._tokens: float = self._capacity
        self._updated: float = 0.0
        self._lock: asyncio.Lock = asyncio.Lock()
        # Bind the clock lazily on first use — there may be no running loop yet
        # at construction time.
        self._clock_started: bool = False

    async def acquire(self) -> None:
        """Block until one token is available, then consume it.

        No-op when the limiter is disabled. Refills the bucket based on elapsed
        wall-clock time, and if it is still short of a full token, sleeps for
        exactly the time needed to earn the remainder before spending it.
        """
        if not self._enabled:
            return

        loop = asyncio.get_event_loop()
        async with self._lock:
            now = loop.time()
            if not self._clock_started:
                # First acquire establishes the time origin; bucket is full.
                self._updated = now
                self._clock_started = True
            else:
                # Add tokens accrued since the last update, capped at capacity.
                elapsed = now - self._updated
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rps)
                self._updated = now

            if self._tokens < 1.0:
                # Wait just long enough to mint the missing fraction of a token.
                deficit = 1.0 - self._tokens
                wait = deficit / self._rps
                await asyncio.sleep(wait)
                # We waited precisely `deficit` worth of tokens; advance the
                # clock and credit them rather than re-measuring (avoids drift).
                self._updated = loop.time()
                self._tokens = min(self._capacity, self._tokens + deficit)

            # Spend one token.
            self._tokens -= 1.0

"""Small, thread-safe sliding-window limits for expensive UI actions.

The limiter is deliberately in-process: it protects a single Streamlit instance
without adding Redis or another service. Deployments with multiple workers
should use a shared edge rate limiter as well.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass


DEFAULT_USER_ACTIONS = 5
DEFAULT_IP_ACTIONS = 20
DEFAULT_WINDOW_SECONDS = 600
DEFAULT_MAX_TRACKED_KEYS = 10_000


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result of peeking at or consuming one action from both buckets."""

    allowed: bool
    limited_by: str | None
    user_limit: int
    ip_limit: int
    user_remaining: int
    ip_remaining: int
    retry_after_seconds: int
    window_seconds: int


class SlidingWindowRateLimiter:
    """Atomically enforce per-user and per-IP action limits."""

    def __init__(
        self,
        *,
        user_limit: int = DEFAULT_USER_ACTIONS,
        ip_limit: int = DEFAULT_IP_ACTIONS,
        window_seconds: int = DEFAULT_WINDOW_SECONDS,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(user_limit, bool) or user_limit < 1:
            raise ValueError("user_limit must be at least 1.")
        if isinstance(ip_limit, bool) or ip_limit < 1:
            raise ValueError("ip_limit must be at least 1.")
        if isinstance(window_seconds, bool) or window_seconds < 1:
            raise ValueError("window_seconds must be at least 1.")
        if isinstance(max_tracked_keys, bool) or max_tracked_keys < 2:
            raise ValueError("max_tracked_keys must be at least 2.")

        self.user_limit = int(user_limit)
        self.ip_limit = int(ip_limit)
        self.window_seconds = int(window_seconds)
        self.max_tracked_keys = int(max_tracked_keys)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()

    @property
    def tracked_keys(self) -> int:
        """Number of active identity buckets, useful for bounded-memory checks."""

        with self._lock:
            return len(self._hits)

    @staticmethod
    def _normalize(value: object, fallback: str) -> str:
        text = str(value).strip() if value is not None else ""
        return text[:256] if text else fallback

    def _active_count(self, key: tuple[str, str], now: float) -> int:
        hits = self._hits.get(key)
        if hits is None:
            return 0
        cutoff = now - self.window_seconds
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if not hits:
            del self._hits[key]
            return 0
        self._hits.move_to_end(key)
        return len(hits)

    def _retry_after(
        self, key: tuple[str, str], now: float, *, expiring_hits: int = 1
    ) -> int:
        """Seconds until the oldest expiring_hits entries free one slot."""

        hits = self._hits.get(key)
        if not hits or len(hits) < expiring_hits:
            return 0
        # This is the last of the oldest entries that must expire before the
        # bucket drops below its limit again.
        expires_at = hits[expiring_hits - 1] + self.window_seconds
        return max(1, math.ceil(expires_at - now))

    def _make_room(self, needed_keys: int) -> None:
        while len(self._hits) + needed_keys > self.max_tracked_keys:
            # Evict the least recently seen bucket. This bounds memory even if
            # an attacker rotates identities; the oldest bucket resets first.
            self._hits.popitem(last=False)

    def _evaluate(
        self, user_id: object, ip_address: object, *, consume: bool
    ) -> RateLimitDecision:
        user_key = ("user", self._normalize(user_id, "anonymous"))
        ip_key = ("ip", self._normalize(ip_address, "unknown"))
        with self._lock:
            now = self._clock()
            user_count = self._active_count(user_key, now)
            ip_count = self._active_count(ip_key, now)
            blocked: list[tuple[int, str]] = []
            if user_count >= self.user_limit:
                blocked.append((self._retry_after(user_key, now), "user"))
            if ip_count >= self.ip_limit:
                blocked.append(
                    (
                        self._retry_after(
                            ip_key, now, expiring_hits=ip_count - self.ip_limit + 1
                        ),
                        "ip",
                    )
                )
            if blocked:
                retry_after, limited_by = max(blocked)
                return RateLimitDecision(
                    allowed=False,
                    limited_by=limited_by,
                    user_limit=self.user_limit,
                    ip_limit=self.ip_limit,
                    user_remaining=max(0, self.user_limit - user_count),
                    ip_remaining=max(0, self.ip_limit - ip_count),
                    retry_after_seconds=retry_after,
                    window_seconds=self.window_seconds,
                )

            if consume:
                new_keys = sum(key not in self._hits for key in (user_key, ip_key))
                self._make_room(new_keys)
                for key in (user_key, ip_key):
                    hits = self._hits.get(key)
                    if hits is None:
                        hits = deque()
                        self._hits[key] = hits
                    hits.append(now)
                    self._hits.move_to_end(key)
                user_count += 1
                ip_count += 1

            return RateLimitDecision(
                allowed=True,
                limited_by=None,
                user_limit=self.user_limit,
                ip_limit=self.ip_limit,
                user_remaining=max(0, self.user_limit - user_count),
                ip_remaining=max(0, self.ip_limit - ip_count),
                retry_after_seconds=0,
                window_seconds=self.window_seconds,
            )

    def check(self, *, user_id: object, ip_address: object) -> RateLimitDecision:
        """Report current availability without consuming an action."""

        return self._evaluate(user_id, ip_address, consume=False)

    def consume(self, *, user_id: object, ip_address: object) -> RateLimitDecision:
        """Atomically allow and record one action, or deny it."""

        return self._evaluate(user_id, ip_address, consume=True)

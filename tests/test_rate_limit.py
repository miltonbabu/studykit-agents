from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.rate_limit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_user_limit_blocks_then_recovers_after_sliding_window() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(
        user_limit=2, ip_limit=10, window_seconds=60, clock=clock
    )

    first = limiter.consume(user_id="browser-a", ip_address="203.0.113.10")
    second = limiter.consume(user_id="browser-a", ip_address="203.0.113.10")
    blocked = limiter.consume(user_id="browser-a", ip_address="203.0.113.10")

    assert first.allowed and first.user_remaining == 1
    assert second.allowed and second.user_remaining == 0
    assert blocked.allowed is False
    assert blocked.limited_by == "user"
    assert blocked.user_remaining == 0
    assert blocked.ip_remaining == 8
    assert blocked.retry_after_seconds == 60

    # A peek reports the same state without recording another hit.
    assert limiter.check(user_id="browser-a", ip_address="203.0.113.10").allowed is False
    clock.advance(60)
    recovered = limiter.consume(user_id="browser-a", ip_address="203.0.113.10")
    assert recovered.allowed is True
    assert recovered.user_remaining == 1
    assert recovered.ip_remaining == 9


def test_ip_limit_is_shared_across_users_and_returns_oldest_retry_time() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(
        user_limit=2, ip_limit=3, window_seconds=60, clock=clock
    )

    assert limiter.consume(user_id="browser-a", ip_address="203.0.113.10").allowed
    clock.advance(10)
    assert limiter.consume(user_id="browser-a", ip_address="203.0.113.10").allowed
    clock.advance(10)
    assert limiter.consume(user_id="browser-b", ip_address="203.0.113.10").allowed
    clock.advance(5)

    blocked = limiter.consume(user_id="browser-b", ip_address="203.0.113.10")
    assert blocked.allowed is False
    assert blocked.limited_by == "ip"
    assert blocked.user_remaining == 1  # the rejected call used no user quota
    assert blocked.ip_remaining == 0
    assert blocked.retry_after_seconds == 35  # first hit at t=1000 expires at t=1060

    # Another browser behind a different address is unaffected by this IP bucket.
    other_ip = limiter.consume(user_id="browser-c", ip_address="203.0.113.11")
    assert other_ip.allowed is True

    clock.advance(35)
    recovered = limiter.consume(user_id="browser-b", ip_address="203.0.113.10")
    assert recovered.allowed is True
    assert recovered.user_remaining == 0
    assert recovered.ip_remaining == 0


def test_concurrent_consumers_cannot_exceed_the_limit() -> None:
    limiter = SlidingWindowRateLimiter(
        user_limit=5, ip_limit=100, window_seconds=60, clock=lambda: 100.0
    )

    with ThreadPoolExecutor(max_workers=20) as pool:
        decisions = list(
            pool.map(
                lambda _: limiter.consume(user_id="same-browser", ip_address="198.51.100.7"),
                range(40),
            )
        )

    assert sum(decision.allowed for decision in decisions) == 5
    assert limiter.check(user_id="same-browser", ip_address="198.51.100.7").limited_by == "user"


def test_tracking_memory_is_bounded_when_identities_rotate() -> None:
    limiter = SlidingWindowRateLimiter(
        user_limit=1,
        ip_limit=100,
        window_seconds=60,
        max_tracked_keys=4,
        clock=lambda: 100.0,
    )

    for index in range(100):
        assert limiter.consume(user_id=f"browser-{index}", ip_address=f"ip-{index}").allowed
        assert limiter.tracked_keys <= 4

    assert limiter.tracked_keys == 4


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("user_limit", 0),
        ("ip_limit", 0),
        ("window_seconds", 0),
        ("max_tracked_keys", 1),
    ],
)
def test_invalid_limiter_settings_are_rejected(keyword: str, value: int) -> None:
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(**{keyword: value})

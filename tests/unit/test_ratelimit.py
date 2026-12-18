"""Sliding-window rate limiter, driven by a fake clock (no sleeping in tests)."""

from __future__ import annotations

import pytest

from app.ratelimit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_up_to_the_limit_then_rejects_with_retry_after() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(3, 60, clock)
    assert [limiter.hit("u1") for _ in range(3)] == [None, None, None]
    clock.now += 10
    assert limiter.hit("u1") == 50  # oldest hit leaves the window 50 s from now


def test_keys_are_independent() -> None:
    limiter = SlidingWindowRateLimiter(1, 60, FakeClock())
    assert limiter.hit("u1") is None
    assert limiter.hit("u1") is not None
    assert limiter.hit("u2") is None


def test_window_slides_rather_than_resetting_on_a_boundary() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, 60, clock)
    limiter.hit("u")
    clock.now += 59
    limiter.hit("u")
    assert limiter.hit("u") is not None  # 2 hits within the last 60 s
    clock.now += 1.5  # first hit is now older than 60 s
    assert limiter.hit("u") is None
    assert limiter.hit("u") is not None


def test_rejected_attempts_are_not_counted() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(1, 60, clock)
    limiter.hit("u")
    for _ in range(50):
        limiter.hit("u")  # hammering while blocked
    clock.now += 60.5
    assert limiter.hit("u") is None


def test_retry_after_is_at_least_one_second() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(1, 60, clock)
    limiter.hit("u")
    clock.now += 59.99
    assert limiter.hit("u") == 1


def test_idle_keys_are_pruned_when_many_are_tracked(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(1, 60, clock)
    monkeypatch.setattr(SlidingWindowRateLimiter, "MAX_KEYS", 5)
    for i in range(6):
        limiter.hit(f"user-{i}")
    clock.now += 61
    limiter.hit("new")
    assert set(limiter._hits) == {"new"}


@pytest.mark.parametrize(("n", "w"), [(0, 60), (5, 0), (-1, 1)])
def test_rejects_nonsense_configuration(n: int, w: float) -> None:
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(n, w)

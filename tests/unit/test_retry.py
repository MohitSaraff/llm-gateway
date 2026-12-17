"""Unit tests for exponential backoff with jitter and retry logic."""

from __future__ import annotations

import random

import pytest

from app.providers.base import (
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
)
from app.resilience.retry import compute_backoff_delay, retry_with_backoff


def test_compute_backoff_delay_bounds() -> None:
    rng = random.Random(42)
    for attempt in range(6):
        delay = compute_backoff_delay(attempt, base_delay=0.25, max_delay=2.0, rng=rng)
        expected_cap = min(2.0, 0.25 * (2**attempt))
        assert 0.0 <= delay <= expected_cap


async def test_retry_with_backoff_succeeds_after_transient_failures() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def flaky_op() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ProviderServerError("upstream 503", provider="openai", status_code=503)
        return "recovered"

    result, attempts = await retry_with_backoff(
        flaky_op,
        max_attempts=3,
        base_delay=0.1,
        max_delay=1.0,
        sleep_fn=fake_sleep,
        rng=random.Random(7),
    )

    assert result == "recovered"
    assert attempts == 3
    assert len(sleeps) == 2


async def test_retry_with_backoff_does_not_retry_client_errors() -> None:
    calls = 0

    async def bad_req() -> str:
        nonlocal calls
        calls += 1
        raise ProviderBadRequestError("invalid prompt", provider="openai", status_code=400)

    with pytest.raises(ProviderBadRequestError):
        await retry_with_backoff(bad_req, max_attempts=3)

    assert calls == 1


async def test_retry_with_backoff_respects_retry_after_capped_by_max_delay() -> None:
    sleeps: list[float] = []
    calls = 0

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def rate_limited() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ProviderRateLimitError("429", provider="openai", retry_after=10.0)
        return "ok"

    result, attempts = await retry_with_backoff(
        rate_limited,
        max_attempts=2,
        max_delay=1.5,
        sleep_fn=fake_sleep,
    )

    assert result == "ok"
    assert attempts == 2
    assert sleeps == [1.5]

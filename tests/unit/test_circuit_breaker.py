"""Unit tests for the per-provider circuit breaker."""

from __future__ import annotations

import pytest

from app.resilience.circuit_breaker import CircuitBreaker, CircuitOpenError, CircuitState


async def test_circuit_breaker_opens_after_threshold_and_recovers() -> None:
    now = 100.0
    cb = CircuitBreaker(
        "openai",
        failure_threshold=3,
        recovery_timeout_seconds=10.0,
        half_open_max_calls=1,
        clock=lambda: now,
    )

    assert cb.state == CircuitState.CLOSED
    await cb.allow_request()
    await cb.record_failure()
    await cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    with pytest.raises(CircuitOpenError) as exc_info:
        await cb.allow_request()
    assert exc_info.value.retry_after_seconds == pytest.approx(10.0)

    # Advance past recovery timeout -> HALF_OPEN allows one probe
    now = 111.0
    assert cb.state == CircuitState.HALF_OPEN
    await cb.allow_request()

    # Concurrent second probe while first is in flight is rejected
    with pytest.raises(CircuitOpenError):
        await cb.allow_request()

    # Probe succeeds -> CLOSED
    await cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.consecutive_failures == 0


async def test_circuit_breaker_reopens_when_half_open_probe_fails() -> None:
    now = 50.0
    cb = CircuitBreaker(
        "anthropic",
        failure_threshold=2,
        recovery_timeout_seconds=15.0,
        clock=lambda: now,
    )

    await cb.record_failure()
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    now = 70.0
    await cb.allow_request()
    assert cb.state == CircuitState.HALF_OPEN

    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    with pytest.raises(CircuitOpenError):
        await cb.allow_request()

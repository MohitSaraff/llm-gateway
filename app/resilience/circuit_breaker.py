"""Per-provider circuit breaker with Closed, Open, and Half-Open states."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from enum import Enum
from typing import Any


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    """Raised when a call is short-circuited because the provider's circuit is open."""

    def __init__(self, provider: str, retry_after_seconds: float) -> None:
        self.provider = provider
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__(
            f"Circuit breaker open for provider '{provider}'; "
            f"probe allowed in {self.retry_after_seconds:.2f}s"
        )


class CircuitBreaker:
    """Asyncio-safe per-provider circuit breaker.

    Transitions:
      - CLOSED -> OPEN when consecutive failures reach `failure_threshold`.
      - OPEN -> HALF_OPEN once `recovery_timeout_seconds` has elapsed since opening.
      - HALF_OPEN -> CLOSED on probe success.
      - HALF_OPEN -> OPEN immediately on probe failure.
    """

    def __init__(
        self,
        provider: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(0.0, recovery_timeout_seconds)
        self.half_open_max_calls = max(1, half_open_max_calls)
        self._clock = clock
        self._lock = asyncio.Lock()

        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None
        self._half_open_in_flight: int = 0

    def _effective_state(self) -> CircuitState:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self.recovery_timeout_seconds:
                return CircuitState.HALF_OPEN
        return self._state

    @property
    def state(self) -> CircuitState:
        return self._effective_state()

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    async def allow_request(self) -> None:
        """Reserve permission to call the upstream provider or raise CircuitOpenError."""
        async with self._lock:
            now = self._clock()
            if self._state == CircuitState.OPEN:
                assert self._opened_at is not None
                elapsed = now - self._opened_at
                if elapsed < self.recovery_timeout_seconds:
                    raise CircuitOpenError(
                        self.provider, self.recovery_timeout_seconds - elapsed
                    )
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0

            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitOpenError(self.provider, self.recovery_timeout_seconds)
                self._half_open_in_flight += 1

    async def record_success(self) -> None:
        """Record a successful upstream call and close the circuit."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    async def record_failure(self) -> None:
        """Record a failed upstream call and open the circuit if threshold is reached."""
        async with self._lock:
            now = self._clock()
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._half_open_in_flight = 0
                self._consecutive_failures += 1
                return

            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "consecutive_failures": self._consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout_seconds,
        }


class CircuitBreakerRegistry:
    """Manages one CircuitBreaker instance per provider."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_timeout_seconds = recovery_timeout_seconds
        self._half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider: str) -> CircuitBreaker:
        if provider not in self._breakers:
            self._breakers[provider] = CircuitBreaker(
                provider,
                failure_threshold=self._failure_threshold,
                recovery_timeout_seconds=self._recovery_timeout_seconds,
                half_open_max_calls=self._half_open_max_calls,
                clock=self._clock,
            )
        return self._breakers[provider]

    def snapshot_all(self) -> dict[str, dict[str, Any]]:
        return {name: breaker.snapshot() for name, breaker in self._breakers.items()}

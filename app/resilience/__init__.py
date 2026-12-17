"""Resilience primitives: circuit breaker, exponential backoff retry, and fallback routing."""

from app.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitOpenError,
    CircuitState,
)
from app.resilience.retry import compute_backoff_delay, retry_with_backoff
from app.resilience.router import AllProvidersFailedError, ResilientRouter, RoutingOutcome

__all__ = [
    "AllProvidersFailedError",
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "CircuitOpenError",
    "CircuitState",
    "ResilientRouter",
    "RoutingOutcome",
    "compute_backoff_delay",
    "retry_with_backoff",
]

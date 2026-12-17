"""Observability: structured logging, DB request logs, Prometheus metrics, and OTel tracing."""

from app.observability.database import RequestLog, RequestLogEntry, RequestLogStore
from app.observability.logging import configure_logging, log_gateway_request
from app.observability.metrics import (
    metrics_router,
    record_circuit_breaker_state,
    record_fallback,
    record_provider_error,
    record_rate_limit_exceeded,
    record_request_metrics,
)
from app.observability.tracing import configure_tracing, get_tracer

__all__ = [
    "RequestLog",
    "RequestLogEntry",
    "RequestLogStore",
    "configure_logging",
    "configure_tracing",
    "get_tracer",
    "log_gateway_request",
    "metrics_router",
    "record_circuit_breaker_state",
    "record_fallback",
    "record_provider_error",
    "record_rate_limit_exceeded",
    "record_request_metrics",
]

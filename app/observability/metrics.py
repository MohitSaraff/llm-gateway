"""Prometheus metrics definitions and /metrics exposition endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.resilience.circuit_breaker import CircuitState

REQUESTS_TOTAL = Counter(
    "llm_gateway_requests_total",
    "Total LLM gateway chat completion requests",
    labelnames=("provider", "model", "status"),
)

REQUEST_DURATION_SECONDS = Histogram(
    "llm_gateway_request_duration_seconds",
    "End-to-end LLM gateway request latency in seconds",
    labelnames=("provider", "model"),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

PROVIDER_ERRORS_TOTAL = Counter(
    "llm_gateway_provider_errors_total",
    "Total upstream provider errors",
    labelnames=("provider", "error_type"),
)

TOKENS_TOTAL = Counter(
    "llm_gateway_tokens_total",
    "Total LLM tokens processed",
    labelnames=("provider", "model", "token_type"),
)

ESTIMATED_COST_USD_TOTAL = Counter(
    "llm_gateway_estimated_cost_usd_total",
    "Cumulative estimated LLM API spend in USD",
    labelnames=("provider", "model"),
)

FALLBACKS_TOTAL = Counter(
    "llm_gateway_fallbacks_total",
    "Total requests served via fallback routing",
    labelnames=("from_provider", "to_provider"),
)

RATE_LIMIT_EXCEEDED_TOTAL = Counter(
    "llm_gateway_rate_limit_exceeded_total",
    "Total requests rejected with HTTP 429 due to rate limits",
    labelnames=("scope",),
)

CIRCUIT_BREAKER_STATE = Gauge(
    "llm_gateway_circuit_breaker_state",
    "Circuit breaker state per provider (0=closed, 1=half_open, 2=open)",
    labelnames=("provider",),
)

_STATE_TO_VALUE = {
    CircuitState.CLOSED: 0,
    CircuitState.HALF_OPEN: 1,
    CircuitState.OPEN: 2,
}


def record_request_metrics(
    *,
    provider: str,
    model: str,
    status: str,
    latency_seconds: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
) -> None:
    REQUESTS_TOTAL.labels(provider=provider, model=model, status=status).inc()
    REQUEST_DURATION_SECONDS.labels(provider=provider, model=model).observe(
        max(0.0, latency_seconds)
    )
    if prompt_tokens > 0:
        TOKENS_TOTAL.labels(provider=provider, model=model, token_type="prompt").inc(prompt_tokens)
    if completion_tokens > 0:
        TOKENS_TOTAL.labels(provider=provider, model=model, token_type="completion").inc(
            completion_tokens
        )
    if estimated_cost_usd > 0:
        ESTIMATED_COST_USD_TOTAL.labels(provider=provider, model=model).inc(estimated_cost_usd)


def record_provider_error(*, provider: str, error_type: str) -> None:
    PROVIDER_ERRORS_TOTAL.labels(provider=provider, error_type=error_type).inc()


def record_fallback(*, from_provider: str, to_provider: str) -> None:
    FALLBACKS_TOTAL.labels(from_provider=from_provider, to_provider=to_provider).inc()


def record_rate_limit_exceeded(*, scope: str) -> None:
    RATE_LIMIT_EXCEEDED_TOTAL.labels(scope=scope).inc()


def record_circuit_breaker_state(*, provider: str, state: CircuitState) -> None:
    CIRCUIT_BREAKER_STATE.labels(provider=provider).set(_STATE_TO_VALUE[state])


metrics_router = APIRouter(tags=["observability"])


@metrics_router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

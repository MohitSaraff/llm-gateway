"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.resilience.circuit_breaker import CircuitBreakerRegistry, CircuitState
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    breakers: CircuitBreakerRegistry | None = getattr(
        request.app.state, "circuit_breakers", None
    )
    snapshot = breakers.snapshot_all() if breakers is not None else {}
    any_open = any(info["state"] == CircuitState.OPEN.value for info in snapshot.values())
    return HealthResponse(
        status="degraded" if any_open else "ok",
        service=settings.app_name,
        circuit_breakers=snapshot,
    )

"""FastAPI application factory for llm-gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from app.config import Settings, get_settings
from app.observability.database import RequestLogStore
from app.observability.logging import configure_logging
from app.observability.metrics import metrics_router, record_circuit_breaker_state
from app.observability.tracing import configure_tracing
from app.providers.registry import ProviderRegistry
from app.ratelimit.token_bucket import RedisTokenBucketRateLimiter
from app.resilience.circuit_breaker import CircuitBreakerRegistry
from app.resilience.router import ResilientRouter
from app.routers import chat, health


def create_app(
    settings: Settings | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
    redis_client: Any = None,
    log_store: RequestLogStore | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(active_settings.provider_timeout_seconds),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

        owns_redis = redis_client is None and active_settings.rate_limit_enabled
        active_redis = redis_client
        if active_redis is None and active_settings.rate_limit_enabled:
            active_redis = Redis.from_url(
                active_settings.redis_url,
                decode_responses=False,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )

        owns_log_store = log_store is None
        active_log_store = log_store or RequestLogStore(active_settings.database_url)
        await active_log_store.init_db()

        registry = ProviderRegistry.from_settings(active_settings, client)
        breakers = CircuitBreakerRegistry(
            failure_threshold=active_settings.cb_failure_threshold,
            recovery_timeout_seconds=active_settings.cb_recovery_timeout_seconds,
            half_open_max_calls=active_settings.cb_half_open_max_calls,
        )
        for name in registry.provider_names:
            breaker = breakers.get(name)
            record_circuit_breaker_state(provider=name, state=breaker.state)

        resilient_router = ResilientRouter(
            registry=registry,
            circuit_breakers=breakers,
            fallback_chains=active_settings.fallback_chains,
            retry_max_attempts=active_settings.retry_max_attempts,
            retry_base_delay_seconds=active_settings.retry_base_delay_seconds,
            retry_max_delay_seconds=active_settings.retry_max_delay_seconds,
        )

        rate_limiter = RedisTokenBucketRateLimiter(
            active_redis,
            enabled=active_settings.rate_limit_enabled,
            fail_open=active_settings.rate_limit_fail_open,
            key_capacity=active_settings.rate_limit_key_capacity,
            key_refill_per_sec=active_settings.rate_limit_key_refill_per_sec,
            model_capacity=active_settings.rate_limit_model_capacity,
            model_refill_per_sec=active_settings.rate_limit_model_refill_per_sec,
        )

        app.state.settings = active_settings
        app.state.http_client = client
        app.state.redis_client = active_redis
        app.state.log_store = active_log_store
        app.state.provider_registry = registry
        app.state.circuit_breakers = breakers
        app.state.resilient_router = resilient_router
        app.state.rate_limiter = rate_limiter
        try:
            yield
        finally:
            if owns_log_store:
                await active_log_store.close()
            if owns_redis and active_redis is not None:
                await active_redis.aclose()
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="Unified OpenAI-compatible proxy for OpenAI, Anthropic, and Gemini.",
        lifespan=lifespan,
    )
    app.state.settings = active_settings

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            content = exc.detail
        else:
            content = {
                "error": {
                    "message": str(exc.detail),
                    "type": "gateway_error",
                    "code": str(exc.status_code),
                }
            }
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(metrics_router)

    configure_tracing(app, active_settings)
    return app


app = create_app()

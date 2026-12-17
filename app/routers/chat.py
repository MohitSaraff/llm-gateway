"""OpenAI-compatible chat completions proxy router."""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.auth import require_api_key
from app.observability.database import RequestLogEntry, RequestLogStore
from app.observability.logging import log_gateway_request
from app.observability.metrics import (
    record_circuit_breaker_state,
    record_fallback,
    record_provider_error,
    record_rate_limit_exceeded,
    record_request_metrics,
)
from app.observability.tracing import get_tracer
from app.providers.base import ProviderError
from app.providers.registry import estimate_cost_usd
from app.ratelimit.token_bucket import RateLimitExceededError, RedisTokenBucketRateLimiter
from app.resilience.circuit_breaker import CircuitBreakerRegistry
from app.resilience.router import ResilientRouter
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelInfo,
    ModelListResponse,
)

router = APIRouter(prefix="/v1", tags=["chat"])
tracer = get_tracer("llm-gateway.chat")

DEFAULT_MODELS = [
    ModelInfo(id="gpt-4o", owned_by="openai"),
    ModelInfo(id="gpt-4o-mini", owned_by="openai"),
    ModelInfo(id="claude-3-5-sonnet-20241022", owned_by="anthropic"),
    ModelInfo(id="claude-3-5-haiku-20241022", owned_by="anthropic"),
    ModelInfo(id="gemini-1.5-pro", owned_by="gemini"),
    ModelInfo(id="gemini-1.5-flash", owned_by="gemini"),
]


def _sync_circuit_breaker_metrics(breakers: CircuitBreakerRegistry) -> None:
    for provider, info in breakers.snapshot_all().items():
        breaker = breakers.get(provider)
        record_circuit_breaker_state(provider=provider, state=breaker.state)
        _ = info


@router.get("/models", response_model=ModelListResponse)
async def list_models(_key_id: str = Depends(require_api_key)) -> ModelListResponse:
    return ModelListResponse(data=DEFAULT_MODELS)


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    key_id: str = Depends(require_api_key),
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail={
                "error": {
                    "message": "Streaming responses are not yet supported by this gateway.",
                    "type": "invalid_request_error",
                    "code": "stream_not_supported",
                }
            },
        )

    request_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:16]}"
    start_time = time.perf_counter()
    log_store: RequestLogStore | None = getattr(request.app.state, "log_store", None)
    breakers: CircuitBreakerRegistry = request.app.state.circuit_breakers
    rate_limiter: RedisTokenBucketRateLimiter = request.app.state.rate_limiter
    resilient_router: ResilientRouter = request.app.state.resilient_router

    with tracer.start_as_current_span("gateway.chat_completion") as span:
        span.set_attribute("llm.requested_model", payload.model)
        span.set_attribute("gateway.request_id", request_id)
        span.set_attribute("gateway.api_key_id", key_id)

        try:
            rl_result = await rate_limiter.check(api_key_id=key_id, model=payload.model)
        except RateLimitExceededError as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            record_rate_limit_exceeded(scope=exc.result.scope)
            record_request_metrics(
                provider="gateway",
                model=payload.model,
                status="rate_limited",
                latency_seconds=latency_ms / 1000.0,
            )
            log_gateway_request(
                request_id=request_id,
                api_key_id=key_id,
                provider="gateway",
                requested_model=payload.model,
                model=payload.model,
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                status="rate_limited",
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                error_message=str(exc),
            )
            if log_store is not None:
                await log_store.record(
                    RequestLogEntry(
                        request_id=request_id,
                        api_key_id=key_id,
                        requested_model=payload.model,
                        provider="gateway",
                        model=payload.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_ms=latency_ms,
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        status="rate_limited",
                        error_message=str(exc),
                    )
                )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error": {
                        "message": str(exc),
                        "type": "rate_limit_error",
                        "code": f"rate_limit_{exc.result.scope}",
                    }
                },
                headers={
                    "Retry-After": exc.retry_after_header,
                    "X-RateLimit-Limit": str(exc.result.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-Request-ID": request_id,
                },
            ) from exc

        response.headers["X-Request-ID"] = request_id
        response.headers["X-RateLimit-Limit"] = str(rl_result.limit)
        response.headers["X-RateLimit-Remaining"] = str(rl_result.remaining)

        try:
            outcome = await resilient_router.route_chat_completion(payload)
        except ProviderError as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            _sync_circuit_breaker_metrics(breakers)
            record_provider_error(provider=exc.provider, error_type=type(exc).__name__)
            record_request_metrics(
                provider=exc.provider,
                model=payload.model,
                status="error",
                latency_seconds=latency_ms / 1000.0,
            )
            log_gateway_request(
                request_id=request_id,
                api_key_id=key_id,
                provider=exc.provider,
                requested_model=payload.model,
                model=payload.model,
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                status="error",
                status_code=exc.status_code,
                error_message=exc.message,
            )
            if log_store is not None:
                await log_store.record(
                    RequestLogEntry(
                        request_id=request_id,
                        api_key_id=key_id,
                        requested_model=payload.model,
                        provider=exc.provider,
                        model=payload.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_ms=latency_ms,
                        status_code=exc.status_code,
                        status="error",
                        error_message=exc.message,
                    )
                )
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "error": {
                        "message": exc.message,
                        "type": "provider_error",
                        "code": exc.provider,
                    }
                },
                headers={"X-Request-ID": request_id},
            ) from exc

        _sync_circuit_breaker_metrics(breakers)
        for failed_provider, _err in outcome.provider_errors:
            record_provider_error(provider=failed_provider, error_type="fallback_trigger")
        if outcome.used_fallback:
            record_fallback(
                from_provider=outcome.primary_provider,
                to_provider=outcome.response.provider,
            )

        usage = outcome.response.completion.usage
        cost_usd = estimate_cost_usd(
            outcome.response.model,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        span.set_attribute("llm.provider", outcome.response.provider)
        span.set_attribute("llm.model", outcome.response.model)
        span.set_attribute("llm.used_fallback", outcome.used_fallback)
        span.set_attribute("llm.prompt_tokens", usage.prompt_tokens)
        span.set_attribute("llm.completion_tokens", usage.completion_tokens)
        span.set_attribute("llm.estimated_cost_usd", cost_usd)

        record_request_metrics(
            provider=outcome.response.provider,
            model=outcome.response.model,
            status="success",
            latency_seconds=total_latency_ms / 1000.0,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            estimated_cost_usd=cost_usd,
        )
        log_gateway_request(
            request_id=request_id,
            api_key_id=key_id,
            provider=outcome.response.provider,
            requested_model=payload.model,
            model=outcome.response.model,
            latency_ms=total_latency_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            estimated_cost_usd=cost_usd,
            status="success",
            status_code=status.HTTP_200_OK,
            used_fallback=outcome.used_fallback,
            attempts=outcome.total_attempts,
        )
        if log_store is not None:
            await log_store.record(
                RequestLogEntry(
                    request_id=request_id,
                    api_key_id=key_id,
                    requested_model=payload.model,
                    provider=outcome.response.provider,
                    model=outcome.response.model,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    estimated_cost_usd=cost_usd,
                    latency_ms=total_latency_ms,
                    status_code=status.HTTP_200_OK,
                    status="success",
                    used_fallback=outcome.used_fallback,
                    attempts=outcome.total_attempts,
                )
            )

        response.headers["X-Gateway-Provider"] = outcome.response.provider
        response.headers["X-Gateway-Model"] = outcome.response.model
        response.headers["X-Gateway-Fallback"] = "true" if outcome.used_fallback else "false"
        response.headers["X-Gateway-Attempts"] = str(outcome.total_attempts)
        return outcome.response.completion

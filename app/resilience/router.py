"""Fallback-aware resilient router combining retries and per-provider circuit breakers."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.providers.base import ProviderBadRequestError, ProviderError, ProviderResponse
from app.providers.registry import ProviderRegistry
from app.resilience.circuit_breaker import CircuitBreakerRegistry, CircuitOpenError
from app.resilience.retry import retry_with_backoff
from app.schemas import ChatCompletionRequest


class AllProvidersFailedError(ProviderError):
    """Raised when both the primary provider and all fallback providers fail."""

    def __init__(self, message: str, *, errors: list[str]) -> None:
        super().__init__(message, provider="gateway", status_code=503, retryable=False)
        self.errors = errors


@dataclass(slots=True)
class RoutingOutcome:
    """Result of executing a chat completion across primary + fallback chain."""

    response: ProviderResponse
    primary_provider: str
    used_fallback: bool
    total_attempts: int
    total_latency_ms: float
    provider_errors: list[tuple[str, str]] = field(default_factory=list)


def _parse_fallback_entry(entry: str) -> tuple[str, str]:
    provider, _, model = entry.partition(":")
    if not provider or not model:
        raise ValueError(f"Invalid fallback entry '{entry}'; expected 'provider:model'")
    return provider.strip(), model.strip()


class ResilientRouter:
    """Routes requests to primary provider with retries, circuit breaker, and fallback chain."""

    def __init__(
        self,
        *,
        registry: ProviderRegistry,
        circuit_breakers: CircuitBreakerRegistry,
        fallback_chains: dict[str, list[str]],
        retry_max_attempts: int = 3,
        retry_base_delay_seconds: float = 0.25,
        retry_max_delay_seconds: float = 4.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.registry = registry
        self.circuit_breakers = circuit_breakers
        self.fallback_chains = fallback_chains
        self.retry_max_attempts = retry_max_attempts
        self.retry_base_delay_seconds = retry_base_delay_seconds
        self.retry_max_delay_seconds = retry_max_delay_seconds
        self._sleep_fn = sleep_fn

    def build_target_chain(self, requested_model: str) -> list[tuple[str, str]]:
        """Return ordered list of (provider_name, model_name) starting with primary."""
        primary_adapter, normalized_model = self.registry.resolve(requested_model)
        targets: list[tuple[str, str]] = [(primary_adapter.name, normalized_model)]
        seen_providers = {primary_adapter.name}

        for entry in self.fallback_chains.get(primary_adapter.name, []):
            fb_provider, fb_model = _parse_fallback_entry(entry)
            if fb_provider not in seen_providers:
                targets.append((fb_provider, fb_model))
                seen_providers.add(fb_provider)

        return targets

    async def route_chat_completion(self, request: ChatCompletionRequest) -> RoutingOutcome:
        targets = self.build_target_chain(request.model)
        primary_provider = targets[0][0]
        total_attempts = 0
        provider_errors: list[tuple[str, str]] = []
        overall_start = time.perf_counter()

        for idx, (provider_name, target_model) in enumerate(targets):
            adapter = self.registry.get(provider_name)
            breaker = self.circuit_breakers.get(provider_name)

            try:
                await breaker.allow_request()
            except CircuitOpenError as exc:
                provider_errors.append((provider_name, str(exc)))
                continue

            async def _call(
                _adapter=adapter, _target_model=target_model
            ) -> ProviderResponse:
                return await _adapter.chat_completion(request, model_override=_target_model)

            try:
                provider_resp, attempts_used = await retry_with_backoff(
                    _call,
                    max_attempts=self.retry_max_attempts,
                    base_delay=self.retry_base_delay_seconds,
                    max_delay=self.retry_max_delay_seconds,
                    sleep_fn=self._sleep_fn,
                )
                total_attempts += attempts_used
                await breaker.record_success()
                total_latency_ms = (time.perf_counter() - overall_start) * 1000.0
                return RoutingOutcome(
                    response=provider_resp,
                    primary_provider=primary_provider,
                    used_fallback=(idx > 0),
                    total_attempts=total_attempts,
                    total_latency_ms=total_latency_ms,
                    provider_errors=provider_errors,
                )
            except ProviderBadRequestError:
                # Client-side validation errors (400) should not trip the breaker or fail over.
                raise
            except ProviderError as exc:
                total_attempts += self.retry_max_attempts if exc.retryable else 1
                await breaker.record_failure()
                provider_errors.append((provider_name, exc.message))

        summary = "; ".join(f"{prov}: {err}" for prov, err in provider_errors)
        raise AllProvidersFailedError(
            f"All providers failed for model '{request.model}': {summary}",
            errors=[f"{prov}: {err}" for prov, err in provider_errors],
        )

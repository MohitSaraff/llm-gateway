"""Model-to-provider routing registry and USD token cost estimator."""

from __future__ import annotations

import httpx

from app.config import Settings
from app.providers.anthropic import AnthropicAdapter
from app.providers.base import BaseProviderAdapter, ProviderBadRequestError
from app.providers.gemini import GeminiAdapter
from app.providers.mock import MockProviderAdapter
from app.providers.openai import OpenAIAdapter

# Approximate USD per 1,000,000 tokens: (prompt_per_1m, completion_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "o1": (15.00, 60.00),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
}

MODEL_ALIASES: dict[str, str] = {
    "claude-3-5-sonnet": "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku": "claude-3-5-haiku-20241022",
}

PROVIDER_PREFIXES: tuple[tuple[str, str], ...] = (
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("text-", "openai"),
    ("claude-", "anthropic"),
    ("gemini-", "gemini"),
)


def resolve_provider_name(model: str) -> str:
    """Resolve an upstream provider name from a model identifier."""
    normalized = model.strip().lower()
    if "/" in normalized:
        explicit_provider, _ = normalized.split("/", 1)
        if explicit_provider in {"openai", "anthropic", "gemini"}:
            return explicit_provider

    for prefix, provider in PROVIDER_PREFIXES:
        if normalized.startswith(prefix):
            return provider

    raise ProviderBadRequestError(
        f"Unsupported model '{model}'. Expected prefix: gpt-, o1, o3, claude-, or gemini-.",
        provider="gateway",
        status_code=400,
    )


def normalize_model_name(model: str) -> str:
    """Strip optional provider prefix and expand known short aliases."""
    cleaned = model.strip()
    if "/" in cleaned:
        prefix, rest = cleaned.split("/", 1)
        if prefix.lower() in {"openai", "anthropic", "gemini"}:
            cleaned = rest
    return MODEL_ALIASES.get(cleaned, cleaned)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a request using the model pricing table."""
    normalized = normalize_model_name(model).lower()
    pricing = MODEL_PRICING_USD_PER_1M.get(normalized)
    if pricing is None:
        for known_model, known_pricing in MODEL_PRICING_USD_PER_1M.items():
            if normalized.startswith(known_model):
                pricing = known_pricing
                break
    if pricing is None:
        return 0.0

    prompt_rate, completion_rate = pricing
    cost = (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000.0
    return round(cost, 8)


class ProviderRegistry:
    """Holds instantiated provider adapters and routes model names to them."""

    def __init__(self, adapters: dict[str, BaseProviderAdapter]) -> None:
        self._adapters = adapters

    @classmethod
    def from_settings(
        cls, settings: Settings, client: httpx.AsyncClient
    ) -> ProviderRegistry:
        if settings.mock_providers:
            adapters: dict[str, BaseProviderAdapter] = {
                "openai": MockProviderAdapter(provider_name="openai", client=client),
                "anthropic": MockProviderAdapter(provider_name="anthropic", client=client),
                "gemini": MockProviderAdapter(provider_name="gemini", client=client),
            }
            return cls(adapters)

        adapters = {
            "openai": OpenAIAdapter(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                client=client,
                timeout_seconds=settings.provider_timeout_seconds,
            ),
            "anthropic": AnthropicAdapter(
                api_key=settings.anthropic_api_key,
                base_url=settings.anthropic_base_url,
                client=client,
                timeout_seconds=settings.provider_timeout_seconds,
                anthropic_version=settings.anthropic_version,
            ),
            "gemini": GeminiAdapter(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
                client=client,
                timeout_seconds=settings.provider_timeout_seconds,
            ),
        }
        return cls(adapters)

    def get(self, provider_name: str) -> BaseProviderAdapter:
        adapter = self._adapters.get(provider_name)
        if adapter is None:
            raise ProviderBadRequestError(
                f"Provider '{provider_name}' is not registered.",
                provider=provider_name,
                status_code=400,
            )
        return adapter

    def resolve(self, model: str) -> tuple[BaseProviderAdapter, str]:
        provider_name = resolve_provider_name(model)
        normalized_model = normalize_model_name(model)
        return self.get(provider_name), normalized_model

    @property
    def provider_names(self) -> list[str]:
        return list(self._adapters.keys())

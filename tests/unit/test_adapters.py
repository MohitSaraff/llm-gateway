"""Unit tests for provider adapters, model routing, and cost estimation."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.providers.anthropic import AnthropicAdapter
from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from app.providers.gemini import GeminiAdapter
from app.providers.openai import OpenAIAdapter
from app.providers.registry import (
    estimate_cost_usd,
    normalize_model_name,
    resolve_provider_name,
)
from app.schemas import ChatCompletionRequest, ChatMessage
from tests.conftest import anthropic_mock_payload, gemini_mock_payload, openai_mock_payload


def _sample_request(model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[
            ChatMessage(role="system", content="You are concise."),
            ChatMessage(role="user", content="Say hi"),
            ChatMessage(role="assistant", content="Hi!"),
            ChatMessage(role="user", content="Again"),
        ],
        temperature=0.3,
        max_tokens=128,
        stop="END",
    )


def test_model_routing_and_normalization() -> None:
    assert resolve_provider_name("gpt-4o") == "openai"
    assert resolve_provider_name("o3-mini") == "openai"
    assert resolve_provider_name("claude-3-5-sonnet") == "anthropic"
    assert resolve_provider_name("gemini-1.5-pro") == "gemini"
    assert resolve_provider_name("anthropic/claude-3-5-haiku") == "anthropic"

    assert normalize_model_name("claude-3-5-sonnet") == "claude-3-5-sonnet-20241022"
    assert normalize_model_name("openai/gpt-4o") == "gpt-4o"

    with pytest.raises(ProviderBadRequestError):
        resolve_provider_name("unknown-model-xyz")


def test_cost_estimation() -> None:
    # gpt-4o: $2.50 / 1M prompt, $10.00 / 1M completion
    assert estimate_cost_usd("gpt-4o", 1_000_000, 1_000_000) == pytest.approx(12.50)
    assert estimate_cost_usd("claude-3-5-sonnet", 1000, 500) == pytest.approx(0.0105)
    assert estimate_cost_usd("unknown-model", 1000, 500) == 0.0


@respx.mock
async def test_openai_adapter_roundtrip() -> None:
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_mock_payload("Pong"))
    )
    async with httpx.AsyncClient() as client:
        adapter = OpenAIAdapter(
            api_key="test-openai-key",
            base_url="https://api.openai.com/v1",
            client=client,
        )
        result = await adapter.chat_completion(_sample_request("gpt-4o"))

    assert route.called
    assert result.provider == "openai"
    assert result.completion.choices[0].message.content == "Pong"
    assert result.completion.usage.total_tokens == 20


@respx.mock
async def test_anthropic_adapter_translation_and_response() -> None:
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=anthropic_mock_payload("Bonjour"))
    )
    async with httpx.AsyncClient() as client:
        adapter = AnthropicAdapter(
            api_key="test-ant-key",
            base_url="https://api.anthropic.com/v1",
            client=client,
        )
        req = _sample_request("claude-3-5-sonnet-20241022")
        payload = adapter.build_payload(req)
        assert payload["system"] == "You are concise."
        assert len(payload["messages"]) == 3
        assert payload["stop_sequences"] == ["END"]

        result = await adapter.chat_completion(req)

    assert route.called
    sent_headers = route.calls[0].request.headers
    assert sent_headers["x-api-key"] == "test-ant-key"
    assert sent_headers["anthropic-version"] == "2023-06-01"
    assert result.provider == "anthropic"
    assert result.completion.choices[0].message.content == "Bonjour"
    assert result.completion.choices[0].finish_reason == "stop"
    assert result.completion.usage.prompt_tokens == 15
    assert result.completion.usage.completion_tokens == 9


@respx.mock
async def test_gemini_adapter_translation_and_response() -> None:
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"
    ).mock(return_value=httpx.Response(200, json=gemini_mock_payload("Salve")))

    async with httpx.AsyncClient() as client:
        adapter = GeminiAdapter(
            api_key="test-gemini-key",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            client=client,
        )
        req = _sample_request("gemini-1.5-pro")
        payload = adapter.build_payload(req)
        assert payload["systemInstruction"] == {"parts": [{"text": "You are concise."}]}
        assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
        assert payload["generationConfig"]["maxOutputTokens"] == 128

        result = await adapter.chat_completion(req)

    assert route.called
    assert route.calls[0].request.url.params["key"] == "test-gemini-key"
    assert result.provider == "gemini"
    assert result.completion.choices[0].message.content == "Salve"
    assert result.completion.usage.total_tokens == 16


@respx.mock
async def test_adapter_error_mapping() -> None:
    async with httpx.AsyncClient() as client:
        adapter = OpenAIAdapter(
            api_key="k", base_url="https://api.openai.com/v1", client=client
        )
        req = _sample_request("gpt-4o")

        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(401, text="bad key")
        )
        with pytest.raises(ProviderAuthError) as exc_info:
            await adapter.chat_completion(req)
        assert not exc_info.value.retryable

        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "3"}, text="slow down")
        )
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await adapter.chat_completion(req)
        assert exc_info.value.retryable
        assert exc_info.value.retry_after == 3.0

        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(503, text="unavailable")
        )
        with pytest.raises(ProviderServerError) as exc_info:
            await adapter.chat_completion(req)
        assert exc_info.value.retryable

        respx.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await adapter.chat_completion(req)
        assert exc_info.value.retryable

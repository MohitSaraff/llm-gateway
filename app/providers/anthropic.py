"""Anthropic Messages API provider adapter."""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.providers.base import (
    BaseProviderAdapter,
    ProviderResponse,
    ProviderServerError,
    ProviderTimeoutError,
    raise_for_provider_status,
)
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)

_STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


class AnthropicAdapter(BaseProviderAdapter):
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        client: httpx.AsyncClient,
        timeout_seconds: float = 30.0,
        anthropic_version: str = "2023-06-01",
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            client=client,
            timeout_seconds=timeout_seconds,
        )
        self.anthropic_version = anthropic_version

    def build_payload(
        self, request: ChatCompletionRequest, *, model_override: str | None = None
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                messages.append({"role": role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": model_override or request.model,
            "max_tokens": request.max_tokens or 1024,
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop_sequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        return payload

    def parse_response(self, data: dict[str, Any], *, model: str) -> ChatCompletionResponse:
        text_blocks = [
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "".join(text_blocks)

        raw_usage = data.get("usage", {})
        prompt_tokens = int(raw_usage.get("input_tokens", 0))
        completion_tokens = int(raw_usage.get("output_tokens", 0))

        finish_reason = _STOP_REASON_MAP.get(data.get("stop_reason", "end_turn"), "stop")

        return ChatCompletionResponse(
            id=data.get("id") or f"chatcmpl-anthropic-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=data.get("model", model),
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> ProviderResponse:
        target_model = model_override or request.model
        payload = self.build_payload(request, model_override=target_model)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            response = await self.client.post(
                f"{self.base_url}/messages",
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"anthropic request timed out after {self.timeout_seconds}s",
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderServerError(
                f"anthropic transport error: {exc}",
                provider=self.name,
                status_code=502,
            ) from exc

        raise_for_provider_status(self.name, response)
        latency_ms = (time.perf_counter() - start) * 1000.0
        completion = self.parse_response(response.json(), model=target_model)
        return ProviderResponse(
            provider=self.name,
            model=completion.model,
            completion=completion,
            latency_ms=latency_ms,
        )

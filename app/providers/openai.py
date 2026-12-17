"""OpenAI Chat Completions provider adapter."""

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


class OpenAIAdapter(BaseProviderAdapter):
    name = "openai"

    def build_payload(
        self, request: ChatCompletionRequest, *, model_override: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_override or request.model,
            "messages": [msg.model_dump(exclude_none=True) for msg in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.user is not None:
            payload["user"] = request.user
        return payload

    def parse_response(self, data: dict[str, Any], *, model: str) -> ChatCompletionResponse:
        choices: list[ChatCompletionChoice] = []
        for idx, raw_choice in enumerate(data.get("choices", [])):
            raw_msg = raw_choice.get("message", {})
            choices.append(
                ChatCompletionChoice(
                    index=raw_choice.get("index", idx),
                    message=ChatMessage(
                        role=raw_msg.get("role", "assistant"),
                        content=raw_msg.get("content") or "",
                    ),
                    finish_reason=raw_choice.get("finish_reason", "stop"),
                )
            )

        raw_usage = data.get("usage", {})
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0))
        completion_tokens = int(raw_usage.get("completion_tokens", 0))
        total_tokens = int(raw_usage.get("total_tokens", prompt_tokens + completion_tokens))

        return ChatCompletionResponse(
            id=data.get("id") or f"chatcmpl-openai-{int(time.time() * 1000)}",
            created=int(data.get("created", int(time.time()))),
            model=data.get("model", model),
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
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
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"openai request timed out after {self.timeout_seconds}s",
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderServerError(
                f"openai transport error: {exc}",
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

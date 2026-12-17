"""Google Gemini generateContent provider adapter."""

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

_FINISH_REASON_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
}


class GeminiAdapter(BaseProviderAdapter):
    name = "gemini"

    def build_payload(
        self, request: ChatCompletionRequest, *, model_override: str | None = None
    ) -> dict[str, Any]:
        del model_override
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        generation_config: dict[str, Any] = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.top_p is not None:
            generation_config["topP"] = request.top_p
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens
        if request.stop is not None:
            generation_config["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if generation_config:
            payload["generationConfig"] = generation_config

        return payload

    def parse_response(self, data: dict[str, Any], *, model: str) -> ChatCompletionResponse:
        choices: list[ChatCompletionChoice] = []
        for idx, candidate in enumerate(data.get("candidates", [])):
            parts = candidate.get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
            finish_reason = _FINISH_REASON_MAP.get(candidate.get("finishReason", "STOP"), "stop")
            choices.append(
                ChatCompletionChoice(
                    index=idx,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                )
            )

        if not choices:
            choices.append(
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=""),
                    finish_reason="stop",
                )
            )

        usage = data.get("usageMetadata", {})
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))
        total_tokens = int(usage.get("totalTokenCount", prompt_tokens + completion_tokens))

        return ChatCompletionResponse(
            id=f"chatcmpl-gemini-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=model,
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
        url = f"{self.base_url}/models/{target_model}:generateContent"

        start = time.perf_counter()
        try:
            response = await self.client.post(
                url,
                params={"key": self.api_key},
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"gemini request timed out after {self.timeout_seconds}s",
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderServerError(
                f"gemini transport error: {exc}",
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

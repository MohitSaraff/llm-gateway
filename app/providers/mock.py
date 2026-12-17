"""Opt-in mock provider adapter for zero-credential local demos."""

from __future__ import annotations

import time

import httpx

from app.providers.base import BaseProviderAdapter, ProviderResponse
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)


class MockProviderAdapter(BaseProviderAdapter):
    """Returns deterministic OpenAI-compatible responses without calling external APIs."""

    def __init__(self, *, provider_name: str, client: httpx.AsyncClient) -> None:
        super().__init__(api_key="mock", base_url="http://mock.local", client=client)
        self.name = provider_name

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> ProviderResponse:
        start = time.perf_counter()
        target_model = model_override or request.model
        last_user_msg = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            request.messages[-1].content,
        )
        reply = f"[mock:{self.name}:{target_model}] Echo: {last_user_msg}"
        prompt_tokens = sum(max(1, len(m.content.split())) for m in request.messages)
        completion_tokens = max(1, len(reply.split()))
        completion = ChatCompletionResponse(
            model=target_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderResponse(
            provider=self.name,
            model=target_model,
            completion=completion,
            latency_ms=latency_ms,
        )

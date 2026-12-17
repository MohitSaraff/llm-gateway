"""OpenAI-compatible chat completions proxy router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth import require_api_key
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelInfo,
    ModelListResponse,
)

router = APIRouter(prefix="/v1", tags=["chat"])

DEFAULT_MODELS = [
    ModelInfo(id="gpt-4o", owned_by="openai"),
    ModelInfo(id="gpt-4o-mini", owned_by="openai"),
    ModelInfo(id="claude-3-5-sonnet-20241022", owned_by="anthropic"),
    ModelInfo(id="claude-3-5-haiku-20241022", owned_by="anthropic"),
    ModelInfo(id="gemini-1.5-pro", owned_by="gemini"),
    ModelInfo(id="gemini-1.5-flash", owned_by="gemini"),
]


@router.get("/models", response_model=ModelListResponse)
async def list_models(_key_id: str = Depends(require_api_key)) -> ModelListResponse:
    return ModelListResponse(data=DEFAULT_MODELS)


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    payload: ChatCompletionRequest,
    _key_id: str = Depends(require_api_key),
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

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "error": {
                "message": f"No provider adapter registered for model '{payload.model}'.",
                "type": "server_error",
                "code": "provider_not_configured",
            }
        },
    )

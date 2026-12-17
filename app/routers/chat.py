"""OpenAI-compatible chat completions proxy router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.auth import require_api_key
from app.providers.base import ProviderError
from app.resilience.router import ResilientRouter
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
    request: Request,
    response: Response,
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

    resilient_router: ResilientRouter = request.app.state.resilient_router
    try:
        outcome = await resilient_router.route_chat_completion(payload)
    except ProviderError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": {
                    "message": exc.message,
                    "type": "provider_error",
                    "code": exc.provider,
                }
            },
        ) from exc

    response.headers["X-Gateway-Provider"] = outcome.response.provider
    response.headers["X-Gateway-Model"] = outcome.response.model
    response.headers["X-Gateway-Fallback"] = "true" if outcome.used_fallback else "false"
    response.headers["X-Gateway-Attempts"] = str(outcome.total_attempts)
    return outcome.response.completion

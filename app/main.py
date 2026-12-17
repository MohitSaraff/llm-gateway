"""FastAPI application factory for llm-gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.providers.registry import ProviderRegistry
from app.routers import chat, health


def create_app(
    settings: Settings | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(active_settings.provider_timeout_seconds),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        app.state.settings = active_settings
        app.state.http_client = client
        app.state.provider_registry = ProviderRegistry.from_settings(active_settings, client)
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="Unified OpenAI-compatible proxy for OpenAI, Anthropic, and Gemini.",
        lifespan=lifespan,
    )
    app.state.settings = active_settings

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            content = exc.detail
        else:
            content = {
                "error": {
                    "message": str(exc.detail),
                    "type": "gateway_error",
                    "code": str(exc.status_code),
                }
            }
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)

    app.include_router(health.router)
    app.include_router(chat.router)
    return app


app = create_app()

"""Base provider adapter interface and normalized error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from app.schemas import ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """Base error raised by upstream provider adapters."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class ProviderTimeoutError(ProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message, provider=provider, status_code=504, retryable=True)


class ProviderRateLimitError(ProviderError):
    def __init__(
        self, message: str, *, provider: str, retry_after: float | None = None
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=429,
            retryable=True,
            retry_after=retry_after,
        )


class ProviderServerError(ProviderError):
    def __init__(self, message: str, *, provider: str, status_code: int = 502) -> None:
        super().__init__(message, provider=provider, status_code=status_code, retryable=True)


class ProviderAuthError(ProviderError):
    def __init__(self, message: str, *, provider: str, status_code: int = 401) -> None:
        super().__init__(message, provider=provider, status_code=status_code, retryable=False)


class ProviderBadRequestError(ProviderError):
    def __init__(self, message: str, *, provider: str, status_code: int = 400) -> None:
        super().__init__(message, provider=provider, status_code=status_code, retryable=False)


@dataclass(slots=True)
class ProviderResponse:
    """Normalized completion response paired with provider metadata."""

    provider: str
    model: str
    completion: ChatCompletionResponse
    latency_ms: float


def raise_for_provider_status(provider: str, response: httpx.Response) -> None:
    """Map an upstream HTTP error response to a typed ProviderError."""
    if response.status_code < 400:
        return

    body_preview = response.text[:500]
    status = response.status_code

    if status in (401, 403):
        raise ProviderAuthError(
            f"{provider} authentication failed ({status}): {body_preview}",
            provider=provider,
            status_code=status,
        )
    if status == 429:
        retry_after_raw = response.headers.get("Retry-After")
        retry_after: float | None = None
        if retry_after_raw:
            try:
                retry_after = float(retry_after_raw)
            except ValueError:
                retry_after = None
        raise ProviderRateLimitError(
            f"{provider} rate limit exceeded (429): {body_preview}",
            provider=provider,
            retry_after=retry_after,
        )
    if status >= 500 or status == 408:
        raise ProviderServerError(
            f"{provider} upstream error ({status}): {body_preview}",
            provider=provider,
            status_code=status,
        )
    raise ProviderBadRequestError(
        f"{provider} rejected request ({status}): {body_preview}",
        provider=provider,
        status_code=status,
    )


class BaseProviderAdapter(ABC):
    """Abstract base class for upstream LLM provider adapters."""

    name: str

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        client: httpx.AsyncClient,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.timeout_seconds = timeout_seconds

    @abstractmethod
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> ProviderResponse:
        """Translate request, call upstream provider, and normalize the response."""

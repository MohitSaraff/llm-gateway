"""Exponential backoff with full jitter for transient provider failures."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.providers.base import ProviderError

T = TypeVar("T")


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    rng: random.Random | None = None,
) -> float:
    """Compute AWS-style Full Jitter exponential backoff delay in seconds.

    delay = uniform(0, min(max_delay, base_delay * 2**attempt))
    """
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    cap = min(max_delay, base_delay * (2**attempt))
    if cap <= 0:
        return 0.0
    generator = rng or random
    return generator.uniform(0.0, cap)


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
) -> tuple[T, int]:
    """Retry `operation` on retryable ProviderErrors with exponential backoff and jitter.

    Returns (result, attempts_used).
    """
    attempts = max(1, max_attempts)
    last_error: ProviderError | None = None

    for attempt in range(attempts):
        try:
            result = await operation()
            return result, attempt + 1
        except ProviderError as exc:
            last_error = exc
            if not exc.retryable or attempt == attempts - 1:
                raise

            if exc.retry_after is not None and exc.retry_after >= 0:
                delay = min(exc.retry_after, max_delay)
            else:
                delay = compute_backoff_delay(
                    attempt, base_delay=base_delay, max_delay=max_delay, rng=rng
                )
            if delay > 0:
                await sleep_fn(delay)

    assert last_error is not None
    raise last_error

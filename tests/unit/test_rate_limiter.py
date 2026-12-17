"""Unit tests for the Redis-backed dual token-bucket rate limiter."""

from __future__ import annotations

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.ratelimit.token_bucket import RateLimitExceededError, RedisTokenBucketRateLimiter
from tests.conftest import FakeTokenBucketRedis


async def test_token_bucket_allows_burst_then_rejects_and_refills() -> None:
    now = 1000.0
    redis = FakeTokenBucketRedis()
    limiter = RedisTokenBucketRateLimiter(
        redis,
        key_capacity=5,
        key_refill_per_sec=1.0,
        model_capacity=2,
        model_refill_per_sec=0.5,
        clock=lambda: now,
    )

    r1 = await limiter.check(api_key_id="keyA", model="gpt-4o")
    assert r1.allowed and r1.remaining == 1

    r2 = await limiter.check(api_key_id="keyA", model="gpt-4o")
    assert r2.allowed and r2.remaining == 0

    # Third call hits per-model limit (refill 0.5/sec -> retry_after 2.0s)
    with pytest.raises(RateLimitExceededError) as exc_info:
        await limiter.check(api_key_id="keyA", model="gpt-4o")
    assert exc_info.value.result.scope == "model"
    assert exc_info.value.retry_after_header == "2"

    # Another model for the same key still works because rejected call did not burn key tokens
    r_other_model = await limiter.check(api_key_id="keyA", model="claude-3-5-sonnet")
    assert r_other_model.allowed

    # Advance 2 seconds -> gpt-4o refills 1 token
    now = 1002.0
    r3 = await limiter.check(api_key_id="keyA", model="gpt-4o")
    assert r3.allowed


async def test_token_bucket_isolates_api_keys() -> None:
    redis = FakeTokenBucketRedis()
    limiter = RedisTokenBucketRateLimiter(
        redis,
        key_capacity=1,
        key_refill_per_sec=0.1,
        model_capacity=5,
        model_refill_per_sec=1.0,
        clock=lambda: 500.0,
    )

    await limiter.check(api_key_id="key1", model="gpt-4o")
    with pytest.raises(RateLimitExceededError) as exc_info:
        await limiter.check(api_key_id="key1", model="gpt-4o")
    assert exc_info.value.result.scope == "api_key"

    # key2 is unaffected
    res = await limiter.check(api_key_id="key2", model="gpt-4o")
    assert res.allowed


async def test_token_bucket_fail_open_on_redis_error() -> None:
    class BrokenRedis:
        async def eval(self, *_args: object, **_kwargs: object) -> None:
            raise RedisConnectionError("redis down")

    limiter = RedisTokenBucketRateLimiter(BrokenRedis(), fail_open=True)
    result = await limiter.check(api_key_id="k", model="gpt-4o")
    assert result.allowed
    assert result.scope == "fail_open"

"""Atomic Redis-backed dual token-bucket rate limiter (per-API-key and per-model)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

# Atomic Lua script checking both per-API-key (KEYS[1]) and per-model (KEYS[2])
# token buckets in a single Redis round-trip. Tokens are only deducted if BOTH
# buckets have sufficient capacity, preventing token leakage on partial rejection.
#
# KEYS: [key_bucket, model_bucket]
# ARGV: [now_sec, key_cap, key_refill, model_cap, model_refill, cost]
# Returns: [allowed (0|1), remaining_key, remaining_model, retry_after_sec, rejected_scope]
DUAL_TOKEN_BUCKET_LUA = """
local key_bucket = KEYS[1]
local model_bucket = KEYS[2]

local now = tonumber(ARGV[1])
local key_cap = tonumber(ARGV[2])
local key_refill = tonumber(ARGV[3])
local model_cap = tonumber(ARGV[4])
local model_refill = tonumber(ARGV[5])
local cost = tonumber(ARGV[6])

local function refill(bucket_key, cap, rate)
    local data = redis.call('HMGET', bucket_key, 'tokens', 'ts')
    local tokens = tonumber(data[1])
    local last_ts = tonumber(data[2])
    if tokens == nil or last_ts == nil then
        tokens = cap
        last_ts = now
    else
        local elapsed = math.max(0, now - last_ts)
        tokens = math.min(cap, tokens + elapsed * rate)
    end
    return tokens
end

local key_tokens = refill(key_bucket, key_cap, key_refill)
local model_tokens = refill(model_bucket, model_cap, model_refill)

local key_ttl = math.max(60, math.ceil((key_cap / math.max(key_refill, 0.0001)) * 2))
local model_ttl = math.max(60, math.ceil((model_cap / math.max(model_refill, 0.0001)) * 2))

if key_tokens < cost or model_tokens < cost then
    local retry_key = 0
    if key_tokens < cost then
        retry_key = (cost - key_tokens) / math.max(key_refill, 0.0001)
    end
    local retry_model = 0
    if model_tokens < cost then
        retry_model = (cost - model_tokens) / math.max(model_refill, 0.0001)
    end

    local retry_after = math.max(retry_key, retry_model)
    local scope = 'api_key'
    if retry_model > retry_key then
        scope = 'model'
    end

    redis.call('HSET', key_bucket, 'tokens', tostring(key_tokens), 'ts', tostring(now))
    redis.call('EXPIRE', key_bucket, key_ttl)
    redis.call('HSET', model_bucket, 'tokens', tostring(model_tokens), 'ts', tostring(now))
    redis.call('EXPIRE', model_bucket, model_ttl)

    return {0, tostring(key_tokens), tostring(model_tokens), tostring(retry_after), scope}
end

key_tokens = key_tokens - cost
model_tokens = model_tokens - cost

redis.call('HSET', key_bucket, 'tokens', tostring(key_tokens), 'ts', tostring(now))
redis.call('EXPIRE', key_bucket, key_ttl)
redis.call('HSET', model_bucket, 'tokens', tostring(model_tokens), 'ts', tostring(now))
redis.call('EXPIRE', model_bucket, model_ttl)

return {1, tostring(key_tokens), tostring(model_tokens), '0', 'ok'}
"""


@dataclass(slots=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: float
    scope: str


class RateLimitExceededError(Exception):
    """Raised when either the per-API-key or per-model token bucket is exhausted."""

    def __init__(self, result: RateLimitResult) -> None:
        self.result = result
        self.retry_after_header = str(max(1, math.ceil(result.retry_after_seconds)))
        super().__init__(
            f"Rate limit exceeded ({result.scope}); retry after {self.retry_after_header}s"
        )


class RedisTokenBucketRateLimiter:
    """Per-API-key and per-model token-bucket limiter backed by Redis."""

    def __init__(
        self,
        redis_client: Any,
        *,
        enabled: bool = True,
        fail_open: bool = True,
        key_capacity: int = 60,
        key_refill_per_sec: float = 1.0,
        model_capacity: int = 30,
        model_refill_per_sec: float = 0.5,
        key_prefix: str = "llm_gw:rl",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis_client
        self.enabled = enabled
        self.fail_open = fail_open
        self.key_capacity = max(1, key_capacity)
        self.key_refill_per_sec = max(0.0001, key_refill_per_sec)
        self.model_capacity = max(1, model_capacity)
        self.model_refill_per_sec = max(0.0001, model_refill_per_sec)
        self.key_prefix = key_prefix
        self._clock = clock

    async def check(
        self,
        *,
        api_key_id: str,
        model: str,
        cost: float = 1.0,
    ) -> RateLimitResult:
        if not self.enabled or self.redis is None:
            return RateLimitResult(
                allowed=True,
                limit=self.key_capacity,
                remaining=self.key_capacity,
                retry_after_seconds=0.0,
                scope="disabled",
            )

        key_bucket = f"{self.key_prefix}:key:{api_key_id}"
        model_bucket = f"{self.key_prefix}:model:{api_key_id}:{model.lower()}"
        now = self._clock()

        try:
            raw = await self.redis.eval(
                DUAL_TOKEN_BUCKET_LUA,
                2,
                key_bucket,
                model_bucket,
                f"{now:.6f}",
                str(self.key_capacity),
                str(self.key_refill_per_sec),
                str(self.model_capacity),
                str(self.model_refill_per_sec),
                str(cost),
            )
        except RedisError as exc:
            logger.warning("Redis rate limiter unavailable (%s); fail_open=%s", exc, self.fail_open)
            if self.fail_open:
                return RateLimitResult(
                    allowed=True,
                    limit=self.key_capacity,
                    remaining=self.key_capacity,
                    retry_after_seconds=0.0,
                    scope="fail_open",
                )
            raise

        allowed = int(raw[0]) == 1
        remaining_key = float(raw[1])
        remaining_model = float(raw[2])
        retry_after = float(raw[3])
        scope_raw = raw[4]
        scope = scope_raw.decode("utf-8") if isinstance(scope_raw, bytes) else str(scope_raw)

        if scope == "model":
            effective_limit = self.model_capacity
            effective_remaining = max(0, int(remaining_model))
        else:
            effective_limit = min(self.key_capacity, self.model_capacity) if allowed else self.key_capacity
            effective_remaining = max(0, int(min(remaining_key, remaining_model))) if allowed else max(0, int(remaining_key))

        result = RateLimitResult(
            allowed=allowed,
            limit=effective_limit,
            remaining=effective_remaining,
            retry_after_seconds=retry_after,
            scope=scope,
        )
        if not result.allowed:
            raise RateLimitExceededError(result)
        return result

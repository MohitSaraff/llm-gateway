"""Shared fixtures and test doubles (in-memory Redis Lua simulator, mock payloads)."""

from __future__ import annotations

from typing import Any

from app.ratelimit.token_bucket import DUAL_TOKEN_BUCKET_LUA


class FakeTokenBucketRedis:
    """In-memory async Redis double implementing DUAL_TOKEN_BUCKET_LUA semantics."""

    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> list[Any]:
        assert script == DUAL_TOKEN_BUCKET_LUA
        assert numkeys == 2
        key_bucket = str(keys_and_args[0])
        model_bucket = str(keys_and_args[1])
        now = float(keys_and_args[2])
        key_cap = float(keys_and_args[3])
        key_refill = float(keys_and_args[4])
        model_cap = float(keys_and_args[5])
        model_refill = float(keys_and_args[6])
        cost = float(keys_and_args[7])

        def refill(bucket_key: str, cap: float, rate: float) -> float:
            if bucket_key not in self._buckets:
                return cap
            tokens, last_ts = self._buckets[bucket_key]
            elapsed = max(0.0, now - last_ts)
            return min(cap, tokens + elapsed * rate)

        key_tokens = refill(key_bucket, key_cap, key_refill)
        model_tokens = refill(model_bucket, model_cap, model_refill)

        if key_tokens < cost or model_tokens < cost:
            retry_key = (cost - key_tokens) / max(key_refill, 0.0001) if key_tokens < cost else 0.0
            retry_model = (
                (cost - model_tokens) / max(model_refill, 0.0001) if model_tokens < cost else 0.0
            )
            retry_after = max(retry_key, retry_model)
            scope = "model" if retry_model > retry_key else "api_key"
            self._buckets[key_bucket] = (key_tokens, now)
            self._buckets[model_bucket] = (model_tokens, now)
            return [0, str(key_tokens), str(model_tokens), str(retry_after), scope]

        key_tokens -= cost
        model_tokens -= cost
        self._buckets[key_bucket] = (key_tokens, now)
        self._buckets[model_bucket] = (model_tokens, now)
        return [1, str(key_tokens), str(model_tokens), "0", "ok"]

    async def aclose(self) -> None:
        return None


def openai_mock_payload(content: str = "Hello from OpenAI", model: str = "gpt-4o") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test-openai",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }


def anthropic_mock_payload(
    content: str = "Hello from Anthropic", model: str = "claude-3-5-sonnet-20241022"
) -> dict[str, Any]:
    return {
        "id": "msg_test_anthropic",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": content}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 15, "output_tokens": 9},
    }


def gemini_mock_payload(content: str = "Hello from Gemini") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": content}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 6,
            "totalTokenCount": 16,
        },
    }

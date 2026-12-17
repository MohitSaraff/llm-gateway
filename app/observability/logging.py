"""Structured JSON logging for gateway requests and lifecycle events."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(h.formatter, JsonLogFormatter) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        root.handlers = [handler]


request_logger = logging.getLogger("llm_gateway.requests")


def log_gateway_request(
    *,
    request_id: str,
    api_key_id: str,
    provider: str,
    requested_model: str,
    model: str,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    estimated_cost_usd: float,
    status: str,
    status_code: int,
    used_fallback: bool = False,
    attempts: int = 1,
    error_message: str | None = None,
) -> None:
    record = {
        "event": "llm_request",
        "request_id": request_id,
        "api_key_id": api_key_id,
        "provider": provider,
        "requested_model": requested_model,
        "model": model,
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "status": status,
        "status_code": status_code,
        "used_fallback": used_fallback,
        "attempts": attempts,
    }
    if error_message:
        record["error_message"] = error_message[:500]
    request_logger.info("gateway request completed", extra={"structured": record})

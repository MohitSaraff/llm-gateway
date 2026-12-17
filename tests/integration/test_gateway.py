"""End-to-end integration tests with mocked upstream providers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import respx
from sqlalchemy import select

from app.config import Settings
from app.main import create_app
from app.observability.database import RequestLog, RequestLogStore
from tests.conftest import (
    FakeTokenBucketRedis,
    anthropic_mock_payload,
    gemini_mock_payload,
    openai_mock_payload,
)


def _test_settings(tmp_path: Path, **overrides: object) -> Settings:
    db_path = tmp_path / "test_gateway.db"
    defaults: dict[str, object] = {
        "gateway_api_keys": "valid-client-key",
        "openai_api_key": "test-openai",
        "anthropic_api_key": "test-anthropic",
        "gemini_api_key": "test-gemini",
        "mock_providers": False,
        "retry_max_attempts": 2,
        "retry_base_delay_seconds": 0.001,
        "retry_max_delay_seconds": 0.005,
        "cb_failure_threshold": 2,
        "cb_recovery_timeout_seconds": 60.0,
        "rate_limit_enabled": True,
        "rate_limit_key_capacity": 20,
        "rate_limit_key_refill_per_sec": 1.0,
        "rate_limit_model_capacity": 20,
        "rate_limit_model_refill_per_sec": 1.0,
        "database_url": f"sqlite+aiosqlite:///{db_path}",
        "otel_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


@asynccontextmanager
async def _gateway_client(
    settings: Settings,
) -> AsyncIterator[tuple[httpx.AsyncClient, RequestLogStore]]:
    redis = FakeTokenBucketRedis()
    log_store = RequestLogStore(settings.database_url)
    async with httpx.AsyncClient() as upstream_client:
        app = create_app(
            settings,
            http_client=upstream_client,
            redis_client=redis,
            log_store=log_store,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                yield client, log_store
    await log_store.close()


async def test_auth_required_and_invalid_key_rejected(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    async with _gateway_client(settings) as (client, _):
        missing = await client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert missing.status_code == 401

        wrong = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer wrong-key"},
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert wrong.status_code == 403

        models = await client.get("/v1/models", headers={"X-API-Key": "valid-client-key"})
        assert models.status_code == 200
        assert len(models.json()["data"]) >= 3


@respx.mock
async def test_routes_to_all_three_providers(tmp_path: Path) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_mock_payload("openai-ok"))
    )
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=anthropic_mock_payload("anthropic-ok"))
    )
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"
    ).mock(return_value=httpx.Response(200, json=gemini_mock_payload("gemini-ok")))

    settings = _test_settings(tmp_path)
    headers = {"Authorization": "Bearer valid-client-key"}
    async with _gateway_client(settings) as (client, _):
        for model, expected_provider, expected_text in [
            ("gpt-4o", "openai", "openai-ok"),
            ("claude-3-5-sonnet", "anthropic", "anthropic-ok"),
            ("gemini-1.5-pro", "gemini", "gemini-ok"),
        ]:
            resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": model, "messages": [{"role": "user", "content": "hello"}]},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Gateway-Provider"] == expected_provider
            assert resp.headers["X-Gateway-Fallback"] == "false"
            assert resp.json()["choices"][0]["message"]["content"] == expected_text


@respx.mock
async def test_provider_outage_triggers_failover_and_trips_circuit_breaker(tmp_path: Path) -> None:
    openai_route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(503, text="OpenAI outage")
    )
    anthropic_route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=anthropic_mock_payload("Served by fallback"))
    )

    settings = _test_settings(tmp_path, cb_failure_threshold=2, retry_max_attempts=2)
    headers = {"Authorization": "Bearer valid-client-key"}
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}

    async with _gateway_client(settings) as (client, log_store):
        # Request 1: OpenAI fails (2 retries) -> fails over to Anthropic -> 200
        r1 = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert r1.status_code == 200
        assert r1.headers["X-Gateway-Provider"] == "anthropic"
        assert r1.headers["X-Gateway-Fallback"] == "true"
        assert r1.json()["choices"][0]["message"]["content"] == "Served by fallback"
        assert openai_route.call_count == 2
        assert anthropic_route.call_count == 1

        # Request 2: OpenAI fails again -> trips circuit breaker (threshold=2) -> Anthropic serves
        r2 = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert r2.status_code == 200
        assert r2.headers["X-Gateway-Provider"] == "anthropic"
        assert openai_route.call_count == 4

        # Health endpoint reflects degraded state with OpenAI breaker OPEN
        health = await client.get("/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "degraded"
        assert health_data["circuit_breakers"]["openai"]["state"] == "open"

        # Request 3: OpenAI circuit is OPEN -> short-circuited without calling OpenAI!
        r3 = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert r3.status_code == 200
        assert r3.headers["X-Gateway-Provider"] == "anthropic"
        assert openai_route.call_count == 4
        assert anthropic_route.call_count == 3

        # Verify request logs persisted to SQLite
        async with log_store.session_factory() as session:
            rows = (await session.execute(select(RequestLog))).scalars().all()
            assert len(rows) == 3
            assert all(row.provider == "anthropic" for row in rows)
            assert all(row.used_fallback for row in rows)
            assert all(row.estimated_cost_usd > 0 for row in rows)

        # Verify Prometheus metrics endpoint exposes gateway metrics
        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "llm_gateway_requests_total" in metrics_text
        assert "llm_gateway_request_duration_seconds" in metrics_text
        assert "llm_gateway_fallbacks_total" in metrics_text
        assert "llm_gateway_circuit_breaker_state" in metrics_text


@respx.mock
async def test_rate_limit_returns_429_with_retry_after(tmp_path: Path) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_mock_payload("ok"))
    )

    settings = _test_settings(
        tmp_path,
        rate_limit_key_capacity=10,
        rate_limit_model_capacity=2,
        rate_limit_model_refill_per_sec=0.5,
    )
    headers = {"Authorization": "Bearer valid-client-key"}
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}

    async with _gateway_client(settings) as (client, _):
        assert (await client.post("/v1/chat/completions", headers=headers, json=body)).status_code == 200
        assert (await client.post("/v1/chat/completions", headers=headers, json=body)).status_code == 200

        limited = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
        assert int(limited.headers["Retry-After"]) >= 1
        assert limited.json()["error"]["type"] == "rate_limit_error"


@respx.mock
async def test_all_providers_down_returns_503(tmp_path: Path) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(503, text="down")
    )
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(502, text="down")
    )
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"
    ).mock(side_effect=httpx.ReadTimeout("timeout"))

    settings = _test_settings(tmp_path, retry_max_attempts=1)
    headers = {"Authorization": "Bearer valid-client-key"}
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}

    async with _gateway_client(settings) as (client, _):
        resp = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert resp.status_code == 503
        assert resp.json()["error"]["type"] == "provider_error"

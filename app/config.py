"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed gateway configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "llm-gateway"
    app_env: str = "development"
    log_level: str = "INFO"

    # Gateway client authentication (comma-separated API keys)
    gateway_api_keys: str = "dev-key-1,dev-key-2"

    # Upstream provider credentials and base URLs
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_version: str = "2023-06-01"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # Opt-in mock mode for zero-credential local demos
    mock_providers: bool = False

    # HTTP timeouts and retry policy
    provider_timeout_seconds: float = 30.0
    retry_max_attempts: int = 3
    retry_base_delay_seconds: float = 0.25
    retry_max_delay_seconds: float = 4.0

    # Per-provider circuit breaker settings
    cb_failure_threshold: int = 5
    cb_recovery_timeout_seconds: float = 30.0
    cb_half_open_max_calls: int = 1

    # Fallback chains per primary provider (provider:default_fallback_model)
    fallback_chains: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "openai": ["anthropic:claude-3-5-sonnet-20241022", "gemini:gemini-1.5-pro"],
            "anthropic": ["openai:gpt-4o", "gemini:gemini-1.5-pro"],
            "gemini": ["openai:gpt-4o", "anthropic:claude-3-5-sonnet-20241022"],
        }
    )

    # Redis & token-bucket rate limiting
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_enabled: bool = True
    rate_limit_fail_open: bool = True
    rate_limit_key_capacity: int = 60
    rate_limit_key_refill_per_sec: float = 1.0
    rate_limit_model_capacity: int = 30
    rate_limit_model_refill_per_sec: float = 0.5

    # Request log persistence (PostgreSQL in Docker, SQLite for local dev)
    database_url: str = "sqlite+aiosqlite:///./llm_gateway.db"

    # OpenTelemetry tracing
    otel_enabled: bool = True
    otel_service_name: str = "llm-gateway"
    otel_exporter_otlp_endpoint: str = ""
    otel_console_export: bool = False

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def valid_api_keys(self) -> list[str]:
        return [key.strip() for key in self.gateway_api_keys.split(",") if key.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

# llm-gateway

A production-style FastAPI LLM gateway/proxy that exposes a single OpenAI-compatible API (`POST /v1/chat/completions`) in front of **OpenAI**, **Anthropic**, and **Google Gemini**, with fallback routing, per-provider circuit breakers, Redis token-bucket rate limiting, request log persistence, Prometheus metrics, and OpenTelemetry tracing.

## Architecture

```mermaid
flowchart LR
    Client["Client / OpenAI SDK"] -->|POST /v1/chat/completions| Auth["API Key Auth<br/>(Bearer / X-API-Key)"]
    Auth --> RL["Dual Token-Bucket Limiter<br/>(Per-Key & Per-Model)"]
    RL <--> Redis[("Redis 7<br/>Atomic Lua Script")]
    RL -->|429 + Retry-After| Client
    RL --> Router["Resilient Router<br/>(Circuit Breaker + Backoff + Fallback)"]

    Router --> OA["OpenAI Adapter<br/>gpt-* / o1 / o3"]
    Router --> AN["Anthropic Adapter<br/>claude-*"]
    Router --> GM["Gemini Adapter<br/>gemini-*"]

    OA --> OpenAI["OpenAI API"]
    AN --> Anthropic["Anthropic API"]
    GM --> Gemini["Gemini API"]

    Router --> Obs["Observability Layer"]
    Obs --> Logs["Structured JSON Logs"]
    Obs --> DB[("PostgreSQL / SQLite<br/>request_logs")]
    Obs --> Prom["Prometheus<br/>GET /metrics"]
    Obs --> OTel["OpenTelemetry<br/>OTLP / Traces"]
```

## Features

- **Unified OpenAI-compatible API**: `POST /v1/chat/completions` and `GET /v1/models` work with `curl` or the standard OpenAI SDK.
- **Multi-provider adapters**: Native async `httpx` translation for OpenAI (`/chat/completions`), Anthropic (`/messages` with system-prompt extraction and stop-reason mapping), and Gemini (`generateContent` with `systemInstruction` and role translation).
- **Resilience**:
  - Per-provider circuit breaker (`closed` → `open` → `half_open` probe).
  - Exponential backoff with AWS-style full jitter for retryable errors (`429`, `5xx`, timeouts).
  - Configurable cross-provider fallback chains when the primary provider errors, times out, or has an open circuit.
- **Rate limiting**: Atomic single-RTT Redis Lua dual token bucket enforcing both per-API-key and per-model limits without leaking tokens on partial rejection; returns `429 Too Many Requests` with `Retry-After` and `X-RateLimit-*` headers.
- **Observability**:
  - Structured JSON logs with latency, token usage, estimated USD cost, fallback status, and request ID.
  - Async SQLAlchemy 2.0 request log persistence (`PostgreSQL` in Docker, `SQLite` for local dev).
  - Prometheus `/metrics` endpoint (request counts, latency histograms, provider error rates, token/cost totals, fallback counts, circuit breaker gauges).
  - OpenTelemetry FastAPI + `httpx` tracing with optional OTLP export.

## Quickstart

### Option 1: Docker Compose (App + Redis + PostgreSQL + Prometheus)

`docker-compose.yml` defaults to `MOCK_PROVIDERS=true` so you can run and test the entire stack immediately without real provider API keys.

```bash
cp .env.example .env
docker compose up -d --build
```

Verify the services are healthy:

```bash
curl -s http://localhost:8000/health | jq
```

Send a sample chat completion request:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-1" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Explain circuit breakers in one sentence."}
    ]
  }' | jq
```

To call live upstream APIs instead of mock responses, populate `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and/or `GEMINI_API_KEY` in `.env` and set `MOCK_PROVIDERS=false`.

| Service    | URL                           |
| ---------- | ----------------------------- |
| Gateway    | `http://localhost:8000`       |
| OpenAPI UI | `http://localhost:8000/docs`  |
| Metrics    | `http://localhost:8000/metrics` |
| Prometheus | `http://localhost:9090`       |

### Option 2: Local Development (Python 3.11+ & SQLite)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

MOCK_PROVIDERS=true RATE_LIMIT_ENABLED=false uvicorn app.main:app --reload
```

## API Examples

### Route by Model Name

```bash
# Routes to OpenAI
curl -i http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}'

# Routes to Anthropic
curl -i http://localhost:8000/v1/chat/completions \
  -H "X-API-Key: dev-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-3-5-sonnet", "messages": [{"role": "user", "content": "Hello"}]}'

# Routes to Gemini
curl -i http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model": "gemini-1.5-pro", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Use with the Official OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dev-key-1",
)

resp = client.chat.completions.create(
    model="claude-3-5-sonnet",
    messages=[{"role": "user", "content": "Hello from the OpenAI SDK!"}],
)
print(resp.choices[0].message.content)
```

### Gateway Response Headers

| Header                  | Meaning                                           |
| ----------------------- | ------------------------------------------------- |
| `X-Request-ID`          | Correlation ID logged in JSON logs & DB           |
| `X-Gateway-Provider`    | Upstream provider that served the response        |
| `X-Gateway-Model`       | Actual model executed (may differ on fallback)    |
| `X-Gateway-Fallback`    | `true` if served via fallback chain, else `false` |
| `X-Gateway-Attempts`    | Total upstream attempts across retries/fallbacks  |
| `X-RateLimit-Limit`     | Active bucket capacity                            |
| `X-RateLimit-Remaining` | Tokens remaining in the limiting bucket           |
| `Retry-After`           | Seconds until next token is available (on `429`)  |

## Running Tests

All unit and integration tests mock upstream provider HTTP calls (`respx`) and use an in-memory Redis Lua simulator plus SQLite — no API keys or external services required:

```bash
pytest -v
ruff check app tests
```

## Project Layout

```text
app/
├── main.py                  # FastAPI app factory & lifespan wiring
├── config.py                # Pydantic Settings configuration
├── auth.py                  # Constant-time API-key auth & fingerprinting
├── schemas.py               # OpenAI-compatible request/response models
├── routers/
│   ├── chat.py              # POST /v1/chat/completions, GET /v1/models
│   └── health.py            # GET /health with circuit breaker status
├── providers/
│   ├── base.py              # Adapter ABC & normalized ProviderError hierarchy
│   ├── openai.py            # OpenAI Chat Completions adapter
│   ├── anthropic.py         # Anthropic Messages API adapter
│   ├── gemini.py            # Google Gemini generateContent adapter
│   ├── mock.py              # Opt-in deterministic mock adapter
│   └── registry.py          # Model routing, aliases & USD pricing table
├── resilience/
│   ├── circuit_breaker.py   # Per-provider Closed/Open/Half-Open breaker
│   ├── retry.py             # Exponential backoff with full jitter
│   └── router.py            # Fallback-aware resilient execution router
├── ratelimit/
│   └── token_bucket.py      # Atomic Redis Lua dual token-bucket limiter
└── observability/
    ├── logging.py           # Structured JSON request logger
    ├── database.py          # Async SQLAlchemy RequestLog store
    ├── metrics.py           # Prometheus metrics & /metrics endpoint
    └── tracing.py           # OpenTelemetry FastAPI + httpx instrumentation
infra/
└── prometheus/
    └── prometheus.yml       # Prometheus scrape config
tests/
├── conftest.py
├── unit/                    # Adapters, circuit breaker, retry, rate limiter
└── integration/             # Full gateway E2E & provider outage failover
```

See [DECISIONS.md](DECISIONS.md) for architecture and engineering tradeoff discussions.

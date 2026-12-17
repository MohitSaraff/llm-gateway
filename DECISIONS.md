# Architecture & Engineering Decisions

This document explains the key design tradeoffs behind `llm-gateway`.

## 1. Rate Limiting: Atomic Redis Lua Dual Token Bucket

**Decision:** Enforce per-API-key and per-model rate limits using a single Redis Lua script (`DUAL_TOKEN_BUCKET_LUA`) implementing two token buckets in one round-trip.

**Why token bucket over fixed or sliding windows?**
- **Burst tolerance with bounded average rate:** LLM workloads are naturally bursty (e.g., an agent fan-out fires 10 parallel tool calls, then idles while waiting for tool results). A fixed window either rejects legitimate bursts or allows 2× boundary spikes across window edges. A token bucket explicitly separates *burst capacity* (`capacity`) from *sustained throughput* (`refill_per_sec`).
- **O(1) memory per key:** Unlike sliding-window logs (which store a timestamp per request in a Redis sorted set), each bucket stores only two scalars (`tokens` and `ts`) in a Redis hash with an automatic `EXPIRE`.
- **Why one atomic Lua script for both buckets?** Checking the per-API-key bucket and per-model bucket in two separate commands creates two bugs: (1) a race condition under concurrency where two requests read the same remaining count, and (2) token leakage where a request passes the global key bucket, fails the tighter per-model bucket, and still burns a global key token. Evaluating both buckets in one Lua script guarantees atomicity, zero token leakage, and a single Redis RTT (~0.5–1.5 ms).
- **Fail-open default (`RATE_LIMIT_FAIL_OPEN=true`):** If Redis suffers a transient blip, failing open preserves availability for paying LLM traffic while logging a warning. Security-strict deployments can flip `RATE_LIMIT_FAIL_OPEN=false` to fail closed.

## 2. Circuit Breaker Thresholds & State Machine

**Decision:** Maintain an in-process per-provider circuit breaker (`closed` → `open` → `half_open`) with defaults `failure_threshold=5`, `recovery_timeout_seconds=30`, and `half_open_max_calls=1`.

**Tradeoffs:**
- **Why 5 consecutive failures?** A single 502 or network blip is handled by per-request retries. Requiring 5 consecutive post-retry failures avoids false-positive tripping on isolated transient errors while still opening within seconds during a real provider outage.
- **Why 30 s recovery timeout and 1 half-open probe?** LLM provider incidents typically last minutes, not milliseconds. Probing every 30 s with a single in-flight request (`half_open_max_calls=1`) prevents a "thundering herd" of queued requests from hammering a recovering provider all at once. If the probe succeeds, the breaker closes immediately; if it fails, it re-opens for another 30 s.
- **Client errors (`400`) do not trip the breaker:** A malformed prompt or unsupported parameter is the caller's fault, not a provider outage. Only upstream server errors (`5xx`), timeouts, rate limits (`429`), and provider auth failures (`401`/`403`) count toward the failure threshold.
- **In-process vs Redis-backed breaker state:** Keeping breaker state in-process avoids adding another network hop to every request and keeps failure detection sub-millisecond. In a multi-replica deployment where synchronized fast-fail across pods matters more than extra Redis load, breaker counters can be promoted to Redis with minimal interface changes.

## 3. Failover Ordering & Retry Policy

**Decision:** Retry transient errors on the primary provider with AWS-style **Full Jitter** exponential backoff (`uniform(0, min(max_delay, base_delay * 2^attempt))`) up to `retry_max_attempts=3`, then fail over across a deterministic cross-provider chain (`openai → anthropic → gemini`, etc.).

**Tradeoffs:**
- **Why retry before failing over?** Cross-provider failover changes the underlying model (e.g., `gpt-4o` → `claude-3-5-sonnet-20241022`), which subtly changes style, latency, and cost. Retrying brief transient errors (with a tight `0.25s` base delay and `4s` cap) keeps responses on the caller's requested model when the blip is momentary.
- **Why Full Jitter?** Synchronized retries from many clients during a provider brownout create retry storms. Full jitter spreads retry attempts uniformly across `[0, cap]`, minimizing contention while keeping median wait time lower than equal jitter.
- **Why capability-tier fallback ordering?** Fallback chains map flagship models to flagship peers (`gpt-4o` ↔ `claude-3-5-sonnet-20241022` ↔ `gemini-1.5-pro`) rather than downgrading silently to a small model. Callers can inspect `X-Gateway-Provider`, `X-Gateway-Model`, and `X-Gateway-Fallback` headers to detect failover transparently.
- **Why `400 Bad Request` never fails over:** Retrying an invalid request against another provider wastes latency and masks client bugs.

## 4. Latency Overhead Budget

Because LLM completions typically take **500 ms to 15+ seconds**, gateway overhead should remain negligible (<1% of P50 latency):

| Stage                        | Typical Overhead | Notes                                                        |
| ---------------------------- | ---------------- | ------------------------------------------------------------ |
| API key auth                 | < 0.1 ms         | Constant-time `hmac.compare_digest` + SHA-256 fingerprint    |
| Redis dual token-bucket      | 0.5 – 1.5 ms     | Single Lua `EVAL` RTT over keep-alive connection             |
| Circuit breaker check        | < 0.05 ms        | In-process `asyncio.Lock`                                    |
| Request/response translation | < 0.2 ms         | Pydantic v2 Rust-backed validation & dict mapping            |
| Prometheus & OTel recording  | < 0.2 ms         | In-memory counters/histograms; OTLP uses `BatchSpanProcessor`|
| DB request log insert        | 1 – 5 ms         | Async `asyncpg` / `aiosqlite` insert                         |

**Total proxy overhead:** ~2–7 ms on the happy path.

**Known tradeoff on DB persistence:** Currently `RequestLogStore.record()` awaits the single `INSERT` before returning the HTTP response so logs are durable and immediately queryable in tests and audits. At very high throughput (>1,000 RPS), this write can be offloaded to an in-memory bounded queue or background worker batch-inserting into Postgres/ClickHouse to remove DB latency from the request critical path entirely.

## 5. Direct `httpx` Adapters vs Provider SDKs

**Decision:** Implement lightweight adapters directly on a shared pooled `httpx.AsyncClient` rather than bundling `openai`, `anthropic`, and `google-generativeai` SDKs.

**Why?**
- **Unified connection pooling & timeout control:** One `httpx.AsyncClient` controls max connections, keep-alive pools, and per-request timeouts consistently across all providers.
- **No duplicate retry loops:** Official SDKs ship with their own hidden retry logic, which fights with a gateway's circuit breaker and fallback timing. Owning the HTTP layer guarantees deterministic retry counts and accurate Prometheus error metrics.
- **Clean OpenTelemetry instrumentation:** `HTTPXClientInstrumentor` automatically traces every outbound provider call without per-SDK patches.

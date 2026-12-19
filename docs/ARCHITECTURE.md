# ORCHESTRA Architecture

## Repository Layout

```text
orchestra-llm-router/
├── backend/
│   ├── config/
│   │   ├── models.local.yaml       # Default dual-node Ollama registry (qwen2.5:1.5b + qwen2:latest)
│   │   └── models.yaml             # Offline mock + cluster template registry
│   ├── deploy/                     # Dockerfile, docker-compose, Prometheus & Grafana configs
│   ├── orchestra/
│   │   ├── adapters/               # Ollama, vLLM, SGLang, OpenAI-compat, Mock adapters
│   │   ├── api/                    # FastAPI app, routes, auth, health poller, failure simulation
│   │   ├── config/                 # Pydantic settings (env prefix: ORCHESTRA_)
│   │   ├── core/                   # Request/response schemas, errors, logging, IDs
│   │   ├── observability/          # Prometheus metrics & OpenTelemetry tracing hooks
│   │   ├── registry/               # ModelRegistry + SSRF-guarded BackendInstance validation
│   │   ├── resources/              # Host CPU/memory & backend metrics monitor
│   │   ├── routing/                # Deterministic Router + CircuitBreakerRegistry
│   │   ├── scheduler/              # Bounded priority & concurrency scheduler
│   │   └── storage/                # Memory, SQLite, PostgreSQL backends
│   └── tests/                      # 116 pytest unit & integration tests
├── desktop/
│   ├── public/                     # Custom SVG favicon
│   ├── src/
│   │   ├── components/             # Dashboard, MetricsChart (Chart.js), RouterView, Layout
│   │   ├── locales/                # en / ru / ja i18n dictionaries
│   │   └── services/api.ts         # Typed HTTP/SSE client for FastAPI control plane
│   └── src-tauri/                  # Tauri 2 native desktop wrapper
└── docs/
    ├── ARCHITECTURE.md
    ├── demo.gif
    └── preview.png
```

## Control-Plane & Inference Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/health/live`, `/health/ready` | Liveness and readiness probes |
| `GET` | `/v1/models` | List registered models, backends, health, and costs |
| `GET` | `/v1/router/status` | Active policy, circuit breakers, scheduler state, `backend_stats`, `latency_history`, `recent_decisions` |
| `PUT` | `/v1/router/policy` | Switch active routing policy (`latency`, `cost`, `fairness`, `health_load`, `load`, `health`, `capability`) |
| `POST` | `/v1/backends/{model_id}/{backend_id}/simulate-failure` | Toggle simulated node failure (`{"failed": true/false}`) and trip/reset circuit breaker |
| `POST` | `/v1/chat/completions` | OpenAI-compatible inference with bounded retry failover and `X-Orchestra-*` telemetry headers |
| `GET` | `/metrics` | Prometheus text exposition |

## Request & Failover Flow

1. Client sends `POST /v1/chat/completions` for `orchestra-local`.
2. `Router.select()` filters out `UNAVAILABLE` / `UNHEALTHY` backends and `OPEN` circuit breakers, scores remaining candidates under the active policy, and returns an ordered list.
3. `routes.py` acquires a `Scheduler` permit and dispatches to the top-ranked backend adapter (`OllamaAdapter`).
4. On retryable backend errors (`BackendUnavailableError`, `BackendTimeoutError`, 5xx/429), `breaker.on_failure()` is recorded and the request immediately fails over to the next candidate in the list.
5. On completion, `AppState.record_backend_result()` updates per-node EMA latency, request counts, token totals, and `latency_history`, and attaches `X-Orchestra-*` headers to the response.

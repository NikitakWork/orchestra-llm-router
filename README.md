# ORCHESTRA — LLM inference router and control plane

ORCHESTRA is a FastAPI gateway that exposes an OpenAI-compatible `/v1/chat/completions` endpoint and routes each request to one of several
LLM backends using a selectable policy, with per-backend circuit breakers and retry on another backend. A React/Tauri console shows node health and request flow.

![Demo](docs/demo.gif)

[Watch Full HD Demo (1080p60 MP4)](https://github.com/NikitakWork/orchestra-llm-router/releases/download/v1.0.0/orchestra-ollama-routing-demo.mp4)

![ORCHESTRA Control Plane](docs/preview.png)

Every claim below is backed by a command whose output is recorded in [docs/verification.md](docs/verification.md) (date, versions, commands, output).
Anything not run is marked "not verified".

## Verified against local Ollama

Run on 2026-12-19, CPU only (4 vCPU, 16 GB), Ollama 0.40.25, models `qwen2.5:1.5b` and `qwen2:latest`, Python 3.13.

- **Tests and static checks:** `pytest` 116 passed (106 original + 10 added); `ruff check` clean; `mypy orchestra` clean with the `otel` extra installed (3 import errors without it); `npm run build` and `tsc --noEmit` pass.
- **Four policies** (`latency`, `cost`, `fairness`, `health_load`) pick backends as expected on an idle two-backend setup (6 requests each, see verification log §2.1).
- **Circuit breaker** with a really dead backend: closed -> open after 5 failed attempts (about 1.1 s), a probe after the 30 s recovery timeout failed and re-opened it, a later probe succeeded and closed it. All client requests returned 200.
- **Failover:** simulated and real backend failures produced no client errors. In-flight requests that hit a dead node were retried on the other one (`X-Orchestra-Failover: true`). Streaming requests fail over only before the first token is sent.
- **SSE streaming and non-streaming** both work; `X-Orchestra-*` headers are present on non-streaming responses only.
- **`/metrics`** parses as valid Prometheus text (36 metric families, `prometheus_client` parser). Scraping by a real Prometheus server was not tested.
- **Load run** (100 requests, concurrency 4, one of two backends disabled at request 50): see [Load run](#load-run).

## Implemented, not benchmarked on live clusters

These exist in the code and have unit tests, but were never run against the real systems:

- **vLLM and SGLang adapters** — tested only against `backend/tests/mock_backend.py`, an in-process mock that imitates the OpenAI-compatible API and the engines' Prometheus metric names. No real vLLM/SGLang server was contacted; no GPU was available.
- **PostgreSQL storage** — tested only with a hand-written fake connection pool (checks that JSON is passed as a string). No PostgreSQL server was started and `asyncpg` is not part of the test environment. The compose file contains no PostgreSQL service.
- **docker-compose / Dockerfile** — not built or started (no Docker daemon in the test environment). Two broken `COPY` lines in the Dockerfile were fixed by reading it; the result is untested. Prometheus scraping and the Grafana dashboard were not exercised.
- **Tauri desktop wrapper** and the web console in a browser — only `vite build` and `tsc --noEmit` were run.
- **OpenTelemetry tracing, GPU telemetry (NVML), SQLite storage** — no live verification beyond unit tests.

## Quick start

Requires Python 3.12+ (3.13 was used for verification; 3.12 was not tried), Node for the console (v22.23.5 was used), and Ollama.

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2:latest
```

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn orchestra.main:app --host 127.0.0.1 --port 8001
```

`orchestra.main` defaults to `config/models.local.yaml` (backends `ollama-fast` and `ollama-quality` on `127.0.0.1:11434`), in-memory storage, and no API keys.
Run it from `backend/` so the relative config path resolves.

```bash
curl -s localhost:8001/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"orchestra-local","messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}' -i
```

Console:

```bash
cd desktop
npm install
npm run dev -- --port 5175
```

Open `http://localhost:5175`. The "Simulate node failure" button needs the gateway started with `ORCHESTRA_ENABLE_SIMULATE_FAILURE=true` (see Security notes); the UI was not re-tested after that default changed.

Tests:

```bash
cd backend
pytest tests -o addopts="" -q   # prints the summary line; the default addopts hides it
ruff check .
pip install -e ".[dev,otel]" && mypy orchestra
```

## Architecture

```mermaid
flowchart LR
    UI["Console (React + Tauri)"] -->|HTTP / SSE| API["FastAPI gateway"]
    API --> Router["Router (policy)"]
    Router --> CB["Circuit breakers"]
    CB --> Sched["Scheduler (global / per-user / per-backend limits)"]
    Sched --> Fast["ollama-fast: qwen2.5:1.5b"]
    Sched --> Quality["ollama-quality: qwen2:latest"]
```

1. `Router.select()` finds the model, checks required capabilities and a rough context-size estimate (4 characters per token, not a tokenizer), drops backends that are unavailable, unhealthy or have an open breaker, scores the rest under the active policy, and returns them ordered.
2. The route takes at most `1 + ORCHESTRA_MAX_RETRIES` candidates (default 2 attempts) and tries them in order. Retryable backend errors (connection errors, timeouts, 5xx, 429) count against that backend's breaker and move to the next candidate.
3. A background poller (default every 10 s) probes backends and updates health.
4. State is in memory by default; SQLite and PostgreSQL storage are optional.

Backend: Python, FastAPI, httpx, Pydantic v2, prometheus_client. Adapters: Ollama, vLLM, SGLang, generic OpenAI-compatible, mock. Frontend: React 18, TypeScript, Tailwind, Chart.js, Vite, Tauri 2. More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Routing policies

Set at runtime with `PUT /v1/router/policy` `{"policy": "<name>"}`; initial value from `ORCHESTRA_ROUTING_POLICY` (default `health_load`). No LLM is involved in routing. Scores are multiplied by health (healthy 1.0, unknown 0.75, degraded 0.5) and a concurrency-headroom factor.

| Policy | Prefers | Observed on the idle local setup |
|---|---|---|
| `latency` | lowest measured EMA latency (falls back to `prior_latency_ms` from config) | `ollama-fast` x6 |
| `cost` | lowest `cost_per_1k_completion_tokens` | `ollama-fast` x6 |
| `fairness` | fewest completed requests | alternates fast / quality |
| `health_load` (default) | backend `weight`, then load, latency and cost mix | `ollama-quality` x6 |
| `capability`, `load`, `health` | variants documented in `docs/ARCHITECTURE.md`; not exercised live | not verified |

Known behaviour: `latency` never retries a backend it has measured as slower, so it does not notice recovery of a slow node. `fairness` counts finished requests, so under concurrency the split is uneven (25/75 and 21/79 in the load run).

## API and headers

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI-compatible; `"stream": true` returns SSE ending with `data: [DONE]`. Optional `X-Priority`, `X-User`, `X-Request-Id`. |
| `GET` | `/v1/models` | registered models and backends with health |
| `POST` / `DELETE` | `/v1/models`, `/v1/models/{id}` | register / remove a model |
| `GET` | `/v1/router/status` | policy, breakers, scheduler, per-backend stats, recent decisions |
| `PUT` | `/v1/router/policy` | switch policy |
| `POST` | `/v1/health/probe` | probe all backends now |
| `POST` | `/v1/backends/{model_id}/{backend_id}/simulate-failure` | body `{"failed": true\|false}`; **404 unless `ORCHESTRA_ENABLE_SIMULATE_FAILURE=true`** |
| `GET` | `/metrics` | Prometheus text; access rules in Security notes |
| `GET` | `/health/live`, `/health/ready` | probes |

Response headers on non-streaming `/v1/chat/completions`:

| Header | Meaning |
|---|---|
| `X-Orchestra-Backend` | backend id that served the request |
| `X-Orchestra-Backend-Model` | model name sent to that backend |
| `X-Orchestra-Policy` | active policy |
| `X-Orchestra-Latency-Ms` | total time including queue wait and failed attempts |
| `X-Orchestra-Failover` | `true` if a later candidate served it after an earlier one failed; stays `false` when a node was excluded before routing |
| `X-Queue-Wait-Ms`, `X-Request-Id` | scheduler wait; request correlation id |

Streaming responses carry only `X-Request-Id`, `Cache-Control` and `X-Accel-Buffering`.

## Load run

Script: [scripts/loadtest_failover.py](scripts/loadtest_failover.py). 100 requests, concurrency 4, policy `fairness`, `max_tokens=16`; `ollama-fast` disabled when the 50th request is issued. CPU-only machine, both models resident, one run per mode. Raw JSON in [docs/loadtest-results/](docs/loadtest-results/).

| | `simulate-failure` | real kill (TCP forwarder) |
|---|---|---|
| Successful responses | 100 / 100 | 100 / 100 |
| Latency p50 / p95 | 6557 / 21808 ms | 1589 / 29234 ms |
| Served by fast / quality | 25 / 75 | 21 / 79 |
| Requests started after the failure that reached the dead backend | 0 of 51 | 0 of 51 |
| Responses retried on the other backend | 0 | 3 |
| Failure -> first survivor response completed | 12012 ms | 4774 ms |

The last row includes model generation time, so it only bounds the switch time from above. The 4x difference in p50 between runs of the same shape shows the latencies are dominated by CPU contention; they are not a benchmark. Reproduce:

```bash
# gateway: ORCHESTRA_ENABLE_SIMULATE_FAILURE=true uvicorn orchestra.main:app --port 8001   (from backend/)
python scripts/loadtest_failover.py --mode simulate --requests 100 --concurrency 4
# real kill: start the gateway with ORCHESTRA_REGISTRY_YAML=<repo>/scripts/models.loadtest.yaml
python scripts/loadtest_failover.py --mode kill-proxy --requests 100 --concurrency 4
```

## Security notes

- **Authentication is off by default.** Set `ORCHESTRA_API_KEYS="key1,key2"` to require `Authorization: Bearer <key>` or `X-API-Key` on all `/v1/*` routes. Keys are not compared in constant time, there is no rate limiting and no per-key identity.
- **`simulate-failure` is disabled by default** (404). Enable with `ORCHESTRA_ENABLE_SIMULATE_FAILURE=true`; it then follows the same API-key rule. It removes a node from rotation for all users.
- **`/metrics`:** with API keys configured it requires a key; without keys it answers only loopback clients unless `ORCHESTRA_METRICS_PUBLIC=true`. Behind a reverse proxy on the same host every client looks like loopback — configure keys in that case.
- **Without API keys, `POST /v1/models` and `DELETE /v1/models/{id}` are open** to anyone who can reach the port. Keep the default bind `127.0.0.1` or set keys. A startup warning is logged when bound to a non-loopback host without keys.
- **CORS:** only origins in `ORCHESTRA_CORS_ORIGINS` (default `localhost:5175`, `127.0.0.1:5175` and Tauri origins), no credentials, all methods and headers. A preflight from another origin gets 400.
- Backend endpoints are SSRF-checked (cloud metadata addresses blocked), but `orchestra.main` allows loopback/private endpoints by default (`ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS=1`), which local Ollama needs.
- No TLS in the app; terminate it in a proxy. The compose file binds published ports to `127.0.0.1` and requires `GRAFANA_ADMIN_PASSWORD`.

## Limitations

- Retries are bounded: `ORCHESTRA_MAX_RETRIES=1` means at most 2 attempts, so with more than two backends the rest are not tried within one request.
- Streaming failover works only before the first chunk is sent; after that, errors are sent as an SSE error event.
- Streaming responses have no `X-Orchestra-*` headers.
- The circuit breaker reports `half_open` only once a request triggers the transition; `/v1/router/status` and `orchestra_circuit_state` show `open` until then. Threshold and recovery are configurable (`ORCHESTRA_BREAKER_FAILURE_THRESHOLD`, `ORCHESTRA_BREAKER_RECOVERY_TIMEOUT_S`, defaults 5 and 30 s).
- Context-limit check uses a 4 characters/token estimate.
- Routing state (latency EMA, request counts, breakers) is per process; there is no shared state between gateway replicas.
- Only CPU Ollama was tested. The `class: "7B"` label in the local config is a label, not a measurement.
- `npm audit` reports 3 vulnerabilities (2 moderate, 1 critical) in frontend dependencies; not triaged.

## License

[MIT](LICENSE)

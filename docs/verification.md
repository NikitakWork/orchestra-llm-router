# Verification log

Date: 2026-12-19 (container clock, UTC). Everything below was run in a single Linux container
(4 vCPU, 16 GB RAM, no GPU, no Docker daemon). Outputs are copied from the actual runs; trimmed where noted.

Versions: Python 3.13.18, Node v22.23.5, npm 10.9.9, Ollama 0.40.25 (CPU), fastapi 0.168.3, uvicorn 0.58.0,
httpx 0.29.0, pydantic 2.14.4, pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8, mypy 2.5.0, prometheus_client 0.27.0.
Models: `qwen2.5:1.5b` (986 MB), `qwen2:latest` (4.4 GB), pulled from the Ollama registry.

Not tested: Python 3.12 (README requires 3.12+; only 3.13 was available), GPUs, vLLM, SGLang, PostgreSQL, Docker.

## 1. Static checks and tests

### 1.1 Installation from the original README (before fixes)

```
$ cd backend && pip install -e ".[dev]"
OSError: Readme file does not exist: README.md
error: metadata-generation-failed
```
Cause: `readme = "README.md"` in `backend/pyproject.toml`, no such file in `backend/`. Fixed (key removed).

### 1.2 Original code (commit 674c803), before fixes

| Check | Command | Result |
|---|---|---|
| Tests | `pytest tests -o addopts="" -v` | `106 passed, 1 warning` (README claim of 106 is correct) |
| ruff | `ruff check .` | `Found 3 errors` (F401, SIM117, I001) |
| mypy | `mypy orchestra` | `Found 5 errors in 2 files`: 2 real (`resources/monitor.py:103-104` Optional `net_io_counters()`), 3 `import-not-found` for `opentelemetry.sdk.*` because the optional `otel` extra was not installed |

The README statement "ruff and mypy pass with 0 errors" was false for the default `.[dev]` install.
Note: `addopts = "-q"` in `pyproject.toml` hides the pytest summary line, so the count needs `-o addopts=""`.

### 1.3 After fixes (this branch)

```
$ ruff check .
All checks passed!
$ pip install -e ".[dev,otel]" && mypy orchestra
Success: no issues found in 44 source files
$ pytest tests -o addopts="" -q
116 passed, 1 warning
```
mypy is clean only with the `otel` extra installed (it is typed against `opentelemetry.sdk`); without it, 3 import errors remain.
The one warning is a Starlette deprecation about `httpx` in `TestClient`.

### 1.4 Frontend

```
$ cd desktop && npm install      # 3 vulnerabilities (2 moderate, 1 critical) reported by npm audit; not addressed
$ npm run build
vite v5.4.21 building for production...
✓ 1621 modules transformed.
dist/assets/index-*.js   455.15 kB │ gzip: 148.37 kB
✓ built in 1.98s
$ npx tsc --noEmit            # exit 0, no output
```
The Tauri native wrapper (`npm run tauri dev`, `src-tauri`, Rust) was **not verified**. The UI was **not** exercised in a browser.
`npm install` rewrote `package-lock.json` (removed 54 lines); that change was reverted and is not part of this branch.

## 2. Live checks against real Ollama

Gateway: `uvicorn orchestra.main:app --host 127.0.0.1 --port 8001` with the default `config/models.local.yaml`
(`ollama-fast` = qwen2.5:1.5b, `ollama-quality` = qwen2:latest), in-memory storage.

### 2.1 Routing policies

Fresh gateway per policy, 6 sequential requests (`"Say OK"`, `max_tokens=8`), backend read from `X-Orchestra-Backend`.

| Policy | Backends chosen (in order) | Matches expectation |
|---|---|---|
| `cost` | fast x6 | yes (0.05 vs 0.30 per 1k completion tokens) |
| `latency` | fast x6 (latency 98-130 ms after warm-up; first request 1.7 s) | yes |
| `fairness` | fast, quality, fast, quality, fast, quality | yes (alternates) |
| `health_load` | quality x6 | yes (weight 1.6 vs 1.0 dominates when idle) |

Caveat: `latency` never samples a backend it has once measured as slower, so it will not discover that a slower node got faster (no exploration).
Caveat: fairness counts completed requests only; under concurrency it is not an even split (see load run: 25/75 and 21/79 over 100 requests).

### 2.2 Circuit breaker (real failure, with timings)

`ollama-fast` was reached through a TCP forwarder (`scripts/tcpproxy.py`, 11435 -> 11434) that was killed, policy `cost`,
`ORCHESTRA_HEALTH_POLL_INTERVAL_S=0` (so the health poller does not hide the effect). Breaker defaults: threshold 5, recovery 30 s.

```
[t+   1.1s] proxy up; warm: (200, 'ollama-fast', 'false') breaker=closed
[t+   1.1s] proxy KILLED (fast backend down)
[t+   1.5s] req1: (200, 'ollama-quality', 'true') state=closed failures=1
[t+   2.1s] req4: (200, 'ollama-quality', 'true') state=closed failures=4
[t+   2.2s] req5: (200, 'ollama-quality', 'true') state=open failures=5
[t+   2.4s] req6: (200, 'ollama-quality', 'false') state=open failures=5     <- fast no longer tried
[t+  33.8s] state before probe req (stored)=open
[t+  34.0s] probe req (backend still down): (200, 'ollama-quality', 'true') state=open   <- half_open probe failed, re-opened
[t+  35.0s] proxy RESTARTED
[t+  35.2s] req right after restart: (200, 'ollama-quality', 'false') state=open
[t+  66.3s] after 31s: (200, 'ollama-fast', 'false') state=closed             <- half_open probe succeeded
```
(req2, req3, req7, req8 trimmed.) Every client request returned 200.
closed -> open took 5 failed attempts (~1.1 s here). open -> half_open happens on the first request after `recovery_timeout_s`;
the stored state stays `open` until then, so `half_open` was **not** observed through `/v1/router/status`
(it is covered by `tests/test_reliability.py:283`). open -> closed: first request after 31 s succeeded on `ollama-fast`.

### 2.3 Failover with `simulate-failure`

```
$ curl -X POST .../v1/backends/orchestra-local/ollama-fast/simulate-failure -d '{"failed":true}'
{"key":"orchestra-local:ollama-fast","failed":true,"health":"unhealthy","breaker":{"state":"open","failures":5,...}}
3 x POST /v1/chat/completions -> http=200, X-Orchestra-Backend: ollama-quality, X-Orchestra-Failover: false
$ ... -d '{"failed":false}'  -> breaker closed; next request -> ollama-fast
```
Simulated failure marks the node unhealthy and opens the breaker, so the router excludes it up front: `X-Orchestra-Failover` stays `false`.
Retry-after-failure (`X-Orchestra-Failover: true`) was observed only with a really dead backend (section 2.2 and 3).
Streaming with a really dead backend: request returned 200, 4 SSE data events, ended with `data: [DONE]`, no error event; the failing backend recorded 1 failure.

### 2.4 Non-streaming, streaming, headers

Non-streaming response headers (verbatim):
```
x-queue-wait-ms: 0.025
x-request-id: req-6b264670...
x-orchestra-backend: ollama-quality
x-orchestra-backend-model: qwen2:latest
x-orchestra-policy: health_load
x-orchestra-latency-ms: 3827.1
x-orchestra-failover: false
```
Streaming (`"stream": true`): SSE chunks with `model` rewritten to `orchestra-local`, a final chunk with empty `choices` and `usage`, then `data: [DONE]`.
Streaming responses carry **only** `Cache-Control`, `X-Accel-Buffering`, `X-Request-Id` — **no `X-Orchestra-*` headers**
(the backend is chosen/retried while the body is being streamed).

### 2.5 `/metrics`

`GET /metrics` -> 200, `content-type: text/plain; version=1.0.0; charset=utf-8`, 20010 bytes.
Parsed with `prometheus_client.parser.text_string_to_metric_families`: 36 metric families parsed without error, including
`orchestra_requests_total`, `orchestra_request_duration_seconds`, `orchestra_ttft_seconds`, `orchestra_circuit_state`, `orchestra_backend_health`.
Not verified: scraping by an actual Prometheus server, the Grafana dashboard.

## 3. Load run with a backend taken out mid-run

Script: `scripts/loadtest_failover.py`. 100 requests, concurrency 4, policy `fairness`, `max_tokens=16`, the target backend
(`ollama-fast`) disabled when the 50th request is issued. CPU-only inference on 4 vCPU with both models resident, so absolute
latencies mostly reflect CPU contention. Raw output: `docs/loadtest-results/`.

| | simulate-failure | real kill (TCP forwarder) |
|---|---|---|
| Requests / success | 100 / 100 (100.0 %) | 100 / 100 (100.0 %) |
| Latency p50 / p95 / mean | 6556.7 / 21808.4 / 9699.7 ms | 1588.9 / 29234.0 / 5522.3 ms |
| Served by fast / quality | 25 / 75 | 21 / 79 |
| Started after the failure, served by target | 0 of 51 | 0 of 51 |
| Responses with `X-Orchestra-Failover: true` | 0 | 3 (in-flight retries) |
| Failure call duration | 5.4 ms | 4.6 ms (process kill) |
| Failure -> first survivor response completed | 12011.6 ms | 4773.7 ms |

Interpretation: after the failure no new request reached the dead backend in either mode; in the real-kill mode 3 requests
in flight hit the dead node and were retried on the survivor without client error. "Failure -> first survivor response" includes
the model's generation time, so it is an upper bound on the routing switch and not a pure switch time. The two runs differ
in p50 by 4x with the same parameters, so treat latency numbers as one sample on a loaded 4-core machine, not a benchmark.
One run per mode; no repetitions.

## 4. Security observations (original code, 674c803)

- Gateway authentication: API keys via `ORCHESTRA_API_KEYS`; **disabled when empty (the default)**. With keys set, `require_auth` guards
  `/v1/chat/completions`, `/v1/models` (incl. POST/DELETE), `/v1/router/*`, `/v1/health/probe`, `simulate-failure`. Keys are compared with `in` on a set
  (not constant-time); no rate limiting; no per-key identity (`user` comes from the request body / `X-User`).
- `simulate-failure`: before the fix, open with the default config (`POST` returned 200 without credentials; verified). It takes a node out of rotation for all users.
- `/metrics`: never had auth (verified 200 without credentials); also exposes host CPU/memory and backend names.
- `/health/live`, `/health/ready`: unauthenticated by design (ready exposes counts only).
- With auth off, `POST /v1/models` / `DELETE /v1/models/{id}` are open: anyone who can reach the port can register a backend endpoint or delete models. The registry has an SSRF guard for endpoints (cloud metadata hosts blocked) but `main.py` forces `ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS=1`, so loopback/private targets are accepted.
- CORS: allow-list from `ORCHESTRA_CORS_ORIGINS` (default localhost:5175, 127.0.0.1:5175, tauri origins), `allow_credentials=False`, methods and headers `*`.
  Verified: preflight from `http://evil.example` -> 400; from `http://localhost:5175` -> 200 with matching `access-control-allow-origin`.
- Default bind is `127.0.0.1`. The Docker image and compose set `0.0.0.0`; compose published `8001`, `9000`, `9090`, `3000` on all host interfaces and Grafana defaulted to `admin/admin`.
- No TLS termination in the app.

### Changes made (this branch)

- `ORCHESTRA_ENABLE_SIMULATE_FAILURE` (default `false`): endpoint answers 404 when off; when on and keys are configured, a key is still required.
- `/metrics`: with keys configured it requires a key; without keys only loopback clients are served unless `ORCHESTRA_METRICS_PUBLIC=true`.
- Startup warning when bound to a non-loopback host with no API keys.
- Compose: ports bound to `127.0.0.1`, Grafana password required, `ORCHESTRA_METRICS_PUBLIC=true` for the Prometheus container.
- Tests: `backend/tests/test_security_defaults.py` (9 tests). Verified by `pytest` only, not re-run against Docker.
- Not changed: open `POST/DELETE /v1/models` when no keys are set; constant-time key compare; rate limiting.

## 5. What the vLLM / SGLang / PostgreSQL / compose coverage actually is

- **vLLM, SGLang** (`tests/test_adapters.py`, `tests/test_reliability.py`): adapters are run in-process against `tests/mock_backend.py`, a small FastAPI app that
  imitates the OpenAI-compatible API and the Prometheus metric names of the two engines (ASGI transport, no sockets). This covers request/stream parsing,
  error normalisation and metric parsing against **fabricated** responses. No real vLLM or SGLang process was ever contacted; real response formats and metric names
  across engine versions are unverified.
- **PostgreSQL** (`tests/test_audit_regressions.py::test_postgres_storage_serializes_jsonb_as_string`): `PostgresStorage` is tested with a hand-written fake
  connection pool; it checks JSON serialisation of arguments only. `asyncpg` is not installed in the test environment; the SQL schema and queries were never executed
  against a PostgreSQL server (`psql` binary exists in the container, no server was started).
  Also: `docker-compose.yml` contains **no PostgreSQL service**; the compose stack uses SQLite.
- **docker-compose / Dockerfile**: no Docker daemon in this environment; neither was built or started. Static finding fixed: the Dockerfile copied
  `README.md` and `docs/`, neither exists in the build context (`backend/`), so the build would have failed. After the fix it is still **not verified**.
  The compose "mock-backend" is the same test mock, not an inference engine.

## 6. Other findings not fixed

- Streaming responses lack `X-Orchestra-*` headers (design limitation, documented).
- `half_open` is only visible after a request triggers `allow()`; `/v1/router/status` and `orchestra_circuit_state` show `open` until then.
- `latency` policy has no exploration; `fairness` counts only completed requests.
- `max_retries=1` => at most 2 attempts per request; with more than 2 backends the rest are never tried.
- `main.py` always sets `ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS=1` (needed for local Ollama).
- Desktop UI's "Simulate node failure" now returns 404 unless the gateway runs with `ORCHESTRA_ENABLE_SIMULATE_FAILURE=true`; the UI was not adapted or tested.
- `npm audit`: 3 vulnerabilities (esbuild <=0.24.2 via vite 5 dev server, i18next <26.3.4, 1 critical not identified in the output captured) — not triaged.

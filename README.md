# ORCHESTRA — Deterministic LLM Inference Router & Control Plane

ORCHESTRA routes OpenAI-compatible inference requests across heterogeneous local and cluster LLM backends with real-time circuit breaking, policy-based node selection, and automatic failover. It ships with a live engineering monitoring console for inspecting per-node latency, token throughput, and failover events.

![Demo](docs/demo.gif)

[Watch Full HD Demo (1080p60 MP4)](https://github.com/NikitakWork/orchestra-llm-router/releases/download/v1.0.0/orchestra-ollama-routing-demo.mp4)

![ORCHESTRA Control Plane](docs/preview.png)

## Key Capabilities

- **Policy-Driven Deterministic Routing:** Switch live between `latency` (measured EMA response time), `cost` (per-1k completion token pricing), `fairness` (request-count balancing), and `health_load` (weighted quality + concurrency headroom).
- **Circuit Breaker & Automatic Failover:** Per-backend circuit breakers (`closed` → `open` → `half_open`) isolate failing nodes and transparently retry/redirect in-flight requests to healthy backends without dropping the client call.
- **Built-In Node Failure Simulation:** Toggle `Simulate node failure` from the dashboard or via `POST /v1/backends/{model_id}/{backend_id}/simulate-failure` to verify failover behavior live.
- **OpenAI-Compatible Gateway:** Exposes `POST /v1/chat/completions` (streaming SSE and non-streaming JSON) with response telemetry headers (`X-Orchestra-Backend`, `X-Orchestra-Backend-Model`, `X-Orchestra-Policy`, `X-Orchestra-Latency-Ms`, `X-Orchestra-Failover`).
- **Zero-Dependency Local Operation:** Runs out of the box against local Ollama (`qwen2.5:1.5b` + `qwen2:latest`) with in-memory state and Prometheus-compatible `/metrics` — no external PostgreSQL, Prometheus, or Grafana required.
- **Engineering Monitoring Console:** React + TypeScript + Chart.js desktop/web UI displaying node health, circuit state, live prompt testing, observed latency per request, and request distribution.

## Architecture & Tech Stack

```mermaid
flowchart LR
    UI["Desktop / Web Console<br/>(React + Chart.js + Tauri)"] -->|HTTP / SSE| API["FastAPI Gateway<br/>(/v1/chat/completions)"]
    API --> Router["Deterministic Router<br/>(latency | cost | fairness | health_load)"]
    Router --> CB["Circuit Breakers<br/>(closed / open / half_open)"]
    CB --> Sched["Priority Scheduler<br/>(global / per-user / per-backend)"]
    Sched --> Fast["ollama-fast<br/>qwen2.5:1.5b (1.0 GB)"]
    Sched --> Quality["ollama-quality<br/>qwen2:latest (4.4 GB)"]
```

- **Backend:** Python 3.12+, FastAPI, Uvicorn, httpx, Pydantic v2, Prometheus client, pytest, ruff, mypy
- **Inference:** Ollama (OpenAI-compatible `/v1/chat/completions`), plus adapters for vLLM, SGLang, and mock testing
- **Frontend:** React 18, TypeScript, Tailwind CSS, Chart.js (`react-chartjs-2`), Vite, Tauri 2

## Quick Start

### 1. Prepare Local Models (Ollama)

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2:latest
```

### 2. Start the ORCHESTRA Backend

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

uvicorn orchestra.main:app --host 127.0.0.1 --port 8001
```

By default, `orchestra.main` loads `config/models.local.yaml` (`orchestra-local` with `ollama-fast` and `ollama-quality`) and in-memory storage. For offline CI/mock testing, run:

```bash
pytest tests -q
```

### 3. Start the Monitoring Console

```bash
cd desktop
npm install
npm run dev -- --port 5175
```

Open `http://localhost:5175` in your browser (or run `npm run tauri dev` for the native desktop wrapper).

## Scope & Engineering Notes

- **Deterministic Routing:** Node selection uses measured latency, configured token cost, request counts, and concurrency headroom — no LLM classifier is used in the routing path.
- **Live Validation Scope:** Verified end-to-end against local Ollama (`qwen2.5:1.5b` and `qwen2:latest`) and 106 automated `pytest` cases (`ruff` and `mypy` pass with 0 errors).
- **Cluster Adapters:** `vLLM`, `SGLang`, `PostgreSQL` storage, and `deploy/docker-compose.yml` are implemented in `backend/` but have not been benchmarked against live multi-GPU clusters.
- **License:** [MIT](LICENSE)

"""Regression tests covering all ORCHESTRA audit findings (ORCH-05..ORCH-19)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from orchestra.adapters.base import BackendMetrics, InferenceAdapter
from orchestra.adapters.ollama import OllamaAdapter
from orchestra.adapters.prometheus import first_value, parse_prometheus
from orchestra.api.app import create_app
from orchestra.benchmarks.__main__ import _build_parser, build_config
from orchestra.benchmarks.runner import BenchmarkRunner
from orchestra.benchmarks.schema import BenchmarkConfig
from orchestra.core.errors import (
    AdapterError,
    BackendUnavailableError,
    PerUserLimitExceededError,
)
from orchestra.core.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    Usage,
)
from orchestra.observability import metrics as M
from orchestra.registry.models import (
    Availability,
    BackendInstance,
    Capability,
    Engine,
    HealthStatus,
    ModelInfo,
)
from orchestra.routing.circuit_breaker import CircuitBreakerRegistry
from orchestra.routing.router import Router
from orchestra.scheduler.scheduler import Scheduler
from orchestra.storage.memory import MemoryStorage
from orchestra.storage.postgres import PostgresStorage
from tests.conftest import make_settings


# --------------------------------------------------------------------------- #
# ORCH-05: Scheduler per_backend_limit per Job
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_scheduler_per_backend_limit_does_not_starve_other_backend():
    sched = Scheduler(
        max_queue_size=10,
        global_concurrency=10,
        per_user_concurrency=10,
        per_backend_concurrency=10,
    )

    async def hold_b1():
        async with sched.acquire(
            request_id="b1-hold", user="u1", backend_key="m:b1", per_backend_limit=1
        ):
            await asyncio.sleep(0.15)

    async def wait_b1():
        async with sched.acquire(
            request_id="b1-wait",
            user="u2",
            backend_key="m:b1",
            per_backend_limit=1,
            queue_wait_timeout_s=0.5,
        ):
            return "b1-ok"

    t_hold = asyncio.create_task(hold_b1())
    await asyncio.sleep(0.02)
    t_wait = asyncio.create_task(wait_b1())
    await asyncio.sleep(0.02)

    # Previously b2 (limit=5) passed 5 into _fair_choice and let b1-wait pass _can_run,
    # starving b2 until queue_wait_timeout_s expired.
    async with sched.acquire(
        request_id="b2-fast",
        user="u3",
        backend_key="m:b2",
        per_backend_limit=5,
        queue_wait_timeout_s=0.1,
    ) as permit:
        assert permit.job.backend_key == "m:b2"

    assert await t_wait == "b1-ok"
    await t_hold


# --------------------------------------------------------------------------- #
# ORCH-06: 4xx and PerUserLimitExceededError must NOT open circuit breaker
# --------------------------------------------------------------------------- #
class _ScriptedAdapter(InferenceAdapter):
    engine = Engine.VLLM

    def __init__(self, *, mode: str = "400", chunks: list[str] | None = None, stall_s: float = 0.0):
        super().__init__(endpoint="mock://scripted", backend_id="b")
        self.mode = mode
        self.chunks = chunks or ["hi"]
        self.stall_s = stall_s
        self.calls = 0

    async def health(self) -> HealthStatus:
        return HealthStatus.HEALTHY

    async def discover_models(self) -> list[ModelInfo]:
        return []

    async def generate(
        self, request: ChatCompletionRequest, *, request_id: str, model_name: str | None = None
    ) -> ChatCompletionResponse:
        self.calls += 1
        if self.mode == "400":
            raise AdapterError(
                "vllm returned 400: bad request",
                request_id=request_id,
                http_status=502,
                retryable=False,
                details={"status_code": 400},
            )
        if self.mode == "500":
            raise BackendUnavailableError(
                "vllm returned 503",
                request_id=request_id,
                retryable=True,
                details={"status_code": 503},
            )
        if self.mode == "stall":
            await asyncio.sleep(self.stall_s)
        return ChatCompletionResponse(
            id=f"chatcmpl-{request_id}",
            model=request.model,
            choices=[Choice(index=0, message=ChatMessage(role="assistant", content="ok"))],
            usage=Usage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )

    async def stream(
        self, request: ChatCompletionRequest, *, request_id: str, model_name: str | None = None
    ) -> AsyncIterator[ChatCompletionChunk]:
        self.calls += 1
        if self.mode == "400":
            raise AdapterError(
                "vllm streaming error 400",
                request_id=request_id,
                http_status=502,
                retryable=False,
                details={"status_code": 400},
            )
        if self.mode == "500":
            raise BackendUnavailableError(
                "vllm streaming failed",
                request_id=request_id,
                retryable=True,
                details={"status_code": 503},
            )
        if self.mode == "stall":
            await asyncio.sleep(self.stall_s)
        for i, text in enumerate(self.chunks):
            yield ChatCompletionChunk(
                id=f"chatcmpl-{request_id}",
                model=request.model,
                choices=[
                    ChunkChoice(
                        index=0,
                        delta=Delta(role="assistant" if i == 0 else None, content=text),
                    )
                ],
            )
        yield ChatCompletionChunk(
            id=f"chatcmpl-{request_id}",
            model=request.model,
            choices=[ChunkChoice(index=0, delta=Delta(), finish_reason="stop")],
            usage=Usage(prompt_tokens=4, completion_tokens=7, total_tokens=11),
        )

    async def metrics(self) -> BackendMetrics:
        return BackendMetrics(health=HealthStatus.HEALTHY, source="scripted")


def test_per_user_limit_error_is_not_retryable():
    assert PerUserLimitExceededError.retryable is False


def test_4xx_and_scheduler_limits_do_not_open_circuit_breaker():
    settings = make_settings(storage_backend="memory", api_keys="", per_user_concurrency=1)
    app = create_app(settings)
    with TestClient(app) as client:
        st = client.app.state.orchestra
        model = ModelInfo(
            model_id="m400",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="b1",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                )
            ],
        )
        asyncio.run(st.registry.register(model))
        st.registry._adapters["m400:b1"] = _ScriptedAdapter(mode="400")

        # 6 sequential 400s must NOT open the breaker (threshold is 5)
        for _ in range(6):
            r = client.post(
                "/v1/chat/completions",
                json={"model": "m400", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 502
        assert st.breakers.for_key("m400:b1").state.value == "closed"

        # Now switch adapter to 500s: 5 failures MUST open the breaker
        st.registry._adapters["m400:b1"] = _ScriptedAdapter(mode="500")
        for _ in range(5):
            r = client.post(
                "/v1/chat/completions",
                json={"model": "m400", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 503
        assert st.breakers.for_key("m400:b1").state.value == "open"


def test_4xx_in_stream_does_not_open_circuit_breaker():
    settings = make_settings(storage_backend="memory", api_keys="")
    app = create_app(settings)
    with TestClient(app) as client:
        st = client.app.state.orchestra
        model = ModelInfo(
            model_id="m400s",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="b1",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                )
            ],
        )
        asyncio.run(st.registry.register(model))
        st.registry._adapters["m400s:b1"] = _ScriptedAdapter(mode="400")

        for _ in range(6):
            r = client.post(
                "/v1/chat/completions",
                json={"model": "m400s", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r.status_code == 200
            assert "backend_error" in r.text
        assert st.breakers.for_key("m400s:b1").state.value == "closed"


# --------------------------------------------------------------------------- #
# ORCH-07: IN_FLIGHT gauge must not double-decrement on CancelledError
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_inflight_gauge_no_double_decrement_on_cancellation():
    settings = make_settings(storage_backend="memory", api_keys="", request_timeout_s=2.0)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        st = app.state.orchestra
        model = ModelInfo(
            model_id="mcancel",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="b1",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                )
            ],
        )
        await st.registry.register(model)
        st.registry._adapters["mcancel:b1"] = _ScriptedAdapter(mode="stall", stall_s=5.0)

        before = M.IN_FLIGHT.labels("mcancel", "b1")._value.get()

        async def do_req():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "mcancel", "messages": [{"role": "user", "content": "hi"}]},
                )

        task = asyncio.create_task(do_req())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        after = M.IN_FLIGHT.labels("mcancel", "b1")._value.get()
        assert after == before
        assert after >= 0

        # Also verify streaming cancellation does not double-decrement IN_FLIGHT
        async def do_stream():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "mcancel", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as resp:
                    await resp.aread()

        st_task = asyncio.create_task(do_stream())
        await asyncio.sleep(0.05)
        st_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await st_task
        await asyncio.sleep(0.05)
        after_stream = M.IN_FLIGHT.labels("mcancel", "b1")._value.get()
        assert after_stream == before
        assert after_stream >= 0


# --------------------------------------------------------------------------- #
# ORCH-08: SSRF validation blocks IPv6, IPv4-mapped IPv6, and bad schemes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com",
        "file:///etc/passwd",
        "gopher://example.com:70",
        "http://[::1]:8000",
        "http://[::ffff:169.254.169.254]:8000",
        "http://[::ffff:127.0.0.1]:8000",
        "http://[fe80::1]:8000",
        "http://[fc00::1]:8000",
        "http://[::]:8000",
        "http://api.localhost:8000",
    ],
)
def test_ssrf_blocks_disallowed_schemes_and_ipv6(bad_url: str):
    with pytest.raises(ValidationError):
        BackendInstance(id="b1", engine=Engine.VLLM, endpoint=bad_url)


@pytest.mark.parametrize(
    "good_url",
    [
        "mock://local",
        "http://vllm-prod.internal:8000",
        "https://inference.example.com",
    ],
)
def test_ssrf_allows_valid_endpoints(good_url: str):
    b = BackendInstance(id="b1", engine=Engine.VLLM, endpoint=good_url)
    assert b.endpoint == good_url


# --------------------------------------------------------------------------- #
# ORCH-09: Streaming timeout and pre-first-chunk failover
# --------------------------------------------------------------------------- #
def test_streaming_failover_before_first_chunk():
    settings = make_settings(storage_backend="memory", api_keys="", max_retries=1)
    app = create_app(settings)
    with TestClient(app) as client:
        st = client.app.state.orchestra
        model = ModelInfo(
            model_id="mfailover",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="b1",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    weight=2.0,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                ),
                BackendInstance(
                    id="b2",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    weight=1.0,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                ),
            ],
        )
        asyncio.run(st.registry.register(model))
        b1_adapter = _ScriptedAdapter(mode="500")
        b2_adapter = _ScriptedAdapter(mode="ok", chunks=["recovered", " stream"])
        st.registry._adapters["mfailover:b1"] = b1_adapter
        st.registry._adapters["mfailover:b2"] = b2_adapter

        r = client.post(
            "/v1/chat/completions",
            json={"model": "mfailover", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r.status_code == 200
        assert "recovered" in r.text
        assert "[DONE]" in r.text
        assert b1_adapter.calls == 1
        assert b2_adapter.calls == 1


def test_streaming_timeout_enforced_and_releases_slot():
    settings = make_settings(storage_backend="memory", api_keys="", request_timeout_s=0.1, max_retries=0)
    app = create_app(settings)
    with TestClient(app) as client:
        st = client.app.state.orchestra
        model = ModelInfo(
            model_id="mstall",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="b1",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    concurrency_limit=4,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                )
            ],
        )
        asyncio.run(st.registry.register(model))
        st.registry._adapters["mstall:b1"] = _ScriptedAdapter(mode="stall", stall_s=2.0)

        r = client.post(
            "/v1/chat/completions",
            json={"model": "mstall", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r.status_code == 200
        assert '"code": "timeout"' in r.text
        assert st.scheduler.active() == 0


# --------------------------------------------------------------------------- #
# ORCH-10 & ORCH-13: CORS & require_auth from app.state
# --------------------------------------------------------------------------- #
def test_cors_allows_desktop_origin(test_client):
    preflight = test_client.options(
        "/v1/models",
        headers={
            "Origin": "http://localhost:5175",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5175"

    resp = test_client.get("/health/live", headers={"Origin": "http://localhost:5175"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5175"


def test_require_auth_reads_app_state_settings():
    settings = make_settings(storage_backend="memory", api_keys="secret-token")
    app = create_app(settings)
    with TestClient(app) as client:
        unauth = client.get("/v1/models")
        assert unauth.status_code == 401
        ok = client.get("/v1/models", headers={"Authorization": "Bearer secret-token"})
        assert ok.status_code == 200


# --------------------------------------------------------------------------- #
# ORCH-14: PostgresStorage passes JSON string to JSONB
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_postgres_storage_serializes_jsonb_as_string():
    recorded_execs: list[tuple[str, tuple]] = []
    stored_models: dict[str, str] = {}
    stored_decisions: list[str] = []

    class _FakeConn:
        async def execute(self, query: str, *args):
            recorded_execs.append((query, args))
            if "INSERT INTO models" in query:
                stored_models[args[0]] = args[1]
            elif "INSERT INTO routing_decisions" in query:
                stored_decisions.append(args[5])
            return "DELETE 1"

        async def fetchrow(self, query: str, *args):
            raw = stored_models.get(args[0])
            return {"data": raw} if raw is not None else None

        async def fetch(self, query: str, *args):
            if "FROM models" in query:
                return [{"data": v} for v in stored_models.values()]
            return [{"data": v} for v in stored_decisions]

    class _FakeAcquire:
        async def __aenter__(self):
            return _FakeConn()

        async def __aexit__(self, *args):
            return None

    class _FakePool:
        def acquire(self):
            return _FakeAcquire()

        async def close(self):
            return None

    storage = PostgresStorage("postgresql://user:pass@db.example.com/orchestra")
    storage._pool = _FakePool()

    model = ModelInfo(
        model_id="pg-model",
        engine=Engine.MOCK,
        capabilities={Capability.STREAMING},
    )
    await storage.upsert_model(model)
    insert_args = recorded_execs[0][1]
    assert isinstance(insert_args[1], str)
    loaded = await storage.get_model("pg-model")
    assert loaded is not None and loaded.model_id == "pg-model"
    all_models = await storage.list_models()
    assert len(all_models) == 1

    await storage.record_decision({"request_id": "r1", "model_id": "pg-model", "ts": 1.0})
    decisions = await storage.list_decisions()
    assert decisions[0]["request_id"] == "r1"


# --------------------------------------------------------------------------- #
# ORCH-15: Benchmark --config and arrival_rate_rps spacing outside semaphore
# --------------------------------------------------------------------------- #
def test_benchmark_config_file_loading_and_cli_override(tmp_path):
    cfg_file = tmp_path / "bench.yaml"
    cfg_file.write_text(
        "base_url: http://127.0.0.1:8001\nmodel: custom-model\nconcurrency: 12\nnum_requests: 30\n",
        encoding="utf-8",
    )
    args = _build_parser().parse_args(["--config", str(cfg_file), "--concurrency", "4"])
    cfg = build_config(args)
    assert cfg.model == "custom-model"
    assert cfg.num_requests == 30
    assert cfg.concurrency == 4


@pytest.mark.asyncio
async def test_benchmark_arrival_rate_does_not_hold_semaphore(monkeypatch):
    cfg = BenchmarkConfig(concurrency=2, num_requests=4, arrival_rate_rps=20.0)
    runner = BenchmarkRunner(cfg)

    async def fast_one(client):
        await asyncio.sleep(0.01)
        from orchestra.benchmarks.schema import RequestSample

        return RequestSample(ok=True, latency_ms=10.0)

    monkeypatch.setattr(runner, "_one", fast_one)
    t0 = time.monotonic()
    samples = await runner._phase(None, 4)  # type: ignore[arg-type]
    elapsed = time.monotonic() - t0
    assert len(samples) == 4
    # 4 requests at 20 rps -> last starts around 0.15s (not serialized inside sem)
    assert 0.12 <= elapsed < 0.4


# --------------------------------------------------------------------------- #
# ORCH-18 & ORCH-19: Router status, auto_model, prometheus parser, OllamaAdapter
# --------------------------------------------------------------------------- #
def test_router_status_endpoint_and_metrics_engine_label(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200

    status = test_client.get("/v1/router/status")
    assert status.status_code == 200
    body = status.json()
    assert body["policy"] == "health_load"
    assert "breakers" in body
    assert "scheduler" in body
    assert len(body["recent_decisions"]) >= 1

    metrics_resp = test_client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert 'orchestra_backend_health{backend="mock-1",engine="mock",model="mock-model"}' in metrics_resp.text


@pytest.mark.asyncio
async def test_router_auto_model_prefers_cheapest_then_shortest_context():
    storage = MemoryStorage()
    from orchestra.registry.registry import ModelRegistry

    registry = ModelRegistry(storage)
    breakers = CircuitBreakerRegistry()
    router = Router(registry, breakers)

    expensive_big = ModelInfo(
        model_id="expensive-big",
        max_context_tokens=32768,
        capabilities={Capability.STREAMING},
        availability=Availability.AVAILABLE,
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                cost_per_1k_completion_tokens=0.5,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
            )
        ],
    )
    cheap_short = ModelInfo(
        model_id="cheap-short",
        max_context_tokens=4096,
        capabilities={Capability.STREAMING},
        availability=Availability.AVAILABLE,
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                cost_per_1k_completion_tokens=0.1,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
            )
        ],
    )
    await registry.register(expensive_big)
    await registry.register(cheap_short)

    chosen = await router.select(
        ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content="hi")]),
        request_id="r-auto",
    )
    assert chosen[0].model.model_id == "cheap-short"


def test_prometheus_parser_accepts_timestamp_and_filters_inf():
    text = (
        'vllm:num_requests_running{model="q"} 4 1700000000000\n'
        "bad_inf Inf\n"
        "bad_neg_inf -Inf\n"
        "bad_nan NaN\n"
    )
    parsed = parse_prometheus(text)
    assert first_value(parsed, "vllm:num_requests_running") == 4.0
    assert "bad_inf" not in parsed
    assert "bad_neg_inf" not in parsed
    assert "bad_nan" not in parsed


@pytest.mark.asyncio
async def test_ollama_adapter_handles_v1_trailing_slash_and_reuses_client():
    adapter = OllamaAdapter(endpoint="http://ollama-host:11434/v1/", backend_id="o1")
    assert adapter._root == "http://ollama-host:11434"
    assert adapter.endpoint == "http://ollama-host:11434/v1"

    called_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(200, text="Ollama is running")

    await adapter.aclose()
    adapter._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=adapter.endpoint,
    )
    assert await adapter.health() == HealthStatus.HEALTHY
    assert called_urls == ["http://ollama-host:11434/"]
    await adapter.aclose()


# --------------------------------------------------------------------------- #
# Demo control-plane endpoints & allow_private_endpoints
# --------------------------------------------------------------------------- #
def test_allow_private_endpoints_still_blocks_cloud_metadata(monkeypatch):
    monkeypatch.setenv("ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS", "1")
    b1 = BackendInstance(id="local-ollama", engine=Engine.OLLAMA, endpoint="http://127.0.0.1:11434")
    b2 = BackendInstance(id="lan-vllm", engine=Engine.VLLM, endpoint="http://192.168.1.50:8000")
    assert b1.endpoint == "http://127.0.0.1:11434"
    assert b2.endpoint == "http://192.168.1.50:8000"

    for meta in ("http://169.254.169.254/latest/meta-data", "http://metadata.google.internal"):
        with pytest.raises(ValidationError):
            BackendInstance(id="meta", engine=Engine.VLLM, endpoint=meta)


def test_router_policy_and_model_crud_and_probe(test_client):
    # Policy update
    r_ok = test_client.put("/v1/router/policy", json={"policy": "latency"})
    assert r_ok.status_code == 200
    assert r_ok.json() == {"policy": "latency"}

    status = test_client.get("/v1/router/status")
    assert status.status_code == 200
    assert status.json()["policy"] == "latency"

    r_bad = test_client.put("/v1/router/policy", json={"policy": "bogus"})
    assert r_bad.status_code == 400

    # Register model
    r_create = test_client.post(
        "/v1/models",
        json={
            "model_id": "demo-custom",
            "engine": "mock",
            "capabilities": ["streaming"],
            "availability": "available",
            "backends": [
                {
                    "id": "demo-b1",
                    "engine": "mock",
                    "endpoint": "mock://local",
                    "health": "unknown",
                    "availability": "unknown",
                }
            ],
        },
    )
    assert r_create.status_code == 201
    assert r_create.json()["id"] == "demo-custom"

    # Health probe updates mock backend from unknown -> healthy/available
    r_probe = test_client.post("/v1/health/probe")
    assert r_probe.status_code == 200
    models = test_client.get("/v1/models").json()["data"]
    demo = next(m for m in models if m["id"] == "demo-custom")
    assert demo["backends"][0]["health"] == "healthy"
    assert demo["backends"][0]["availability"] == "available"

    # Delete model
    r_del = test_client.delete("/v1/models/demo-custom")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": "demo-custom"}
    r_del_again = test_client.delete("/v1/models/demo-custom")
    assert r_del_again.status_code == 404

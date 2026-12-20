"""Tests for fairness/latency/cost routing policies and simulated node failure / failover."""

from __future__ import annotations

from fastapi.testclient import TestClient

from orchestra.api.app import create_app
from orchestra.config.settings import Settings
from orchestra.registry.models import (
    Availability,
    BackendInstance,
    Capability,
    Engine,
    HealthStatus,
    ModelInfo,
)


def _make_two_backend_app() -> TestClient:
    settings = Settings(
        storage_backend="memory",
        api_keys="",
        health_poll_interval_s=0,
        registry_yaml="/nonexistent.yaml",
        max_retries=1,
        enable_simulate_failure=True,
    )
    app = create_app(settings)
    client = TestClient(app)
    return client


def test_policies_and_simulate_failure_failover():
    with _make_two_backend_app() as client:
        st = client.app.state.orchestra
        import asyncio

        model = ModelInfo(
            model_id="dual-mock",
            engine=Engine.MOCK,
            capabilities={Capability.STREAMING},
            availability=Availability.AVAILABLE,
            backends=[
                BackendInstance(
                    id="fast-node",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    backend_model="fast-m",
                    weight=1.0,
                    cost_per_1k_completion_tokens=0.05,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                    metadata={"prior_latency_ms": 200.0},
                ),
                BackendInstance(
                    id="quality-node",
                    engine=Engine.MOCK,
                    endpoint="mock://local",
                    backend_model="quality-m",
                    weight=1.6,
                    cost_per_1k_completion_tokens=0.30,
                    health=HealthStatus.HEALTHY,
                    availability=Availability.AVAILABLE,
                    metadata={"prior_latency_ms": 1500.0},
                ),
            ],
        )
        asyncio.run(st.registry.register(model))

        # 1. latency prefers fast-node (prior 200ms vs 1500ms)
        r = client.put("/v1/router/policy", json={"policy": "latency"})
        assert r.status_code == 200
        res1 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res1.status_code == 200
        assert res1.headers["x-orchestra-backend"] == "fast-node"

        # 2. cost prefers fast-node ($0.05 vs $0.30)
        r = client.put("/v1/router/policy", json={"policy": "cost"})
        assert r.status_code == 200
        res2 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res2.status_code == 200
        assert res2.headers["x-orchestra-backend"] == "fast-node"

        # 3. fairness balances toward the node with fewer requests (quality-node has 0, fast-node has 2)
        r = client.put("/v1/router/policy", json={"policy": "fairness"})
        assert r.status_code == 200
        res3 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res3.status_code == 200
        assert res3.headers["x-orchestra-backend"] == "quality-node"

        # 4. health_load prefers quality-node (weight 1.6 vs 1.0)
        r = client.put("/v1/router/policy", json={"policy": "health_load"})
        assert r.status_code == 200
        res4 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res4.status_code == 200
        assert res4.headers["x-orchestra-backend"] == "quality-node"

        # 5. Simulate node failure on fast-node -> circuit opens, latency policy routes to quality-node
        sim = client.post(
            "/v1/backends/dual-mock/fast-node/simulate-failure",
            json={"failed": True},
        )
        assert sim.status_code == 200
        assert sim.json()["breaker"]["state"] == "open"

        client.put("/v1/router/policy", json={"policy": "latency"})
        res5 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res5.status_code == 200
        assert res5.headers["x-orchestra-backend"] == "quality-node"

        # 6. Recover fast-node -> circuit closes, latency policy routes back to fast-node
        rec = client.post(
            "/v1/backends/dual-mock/fast-node/simulate-failure",
            json={"failed": False},
        )
        assert rec.status_code == 200
        assert rec.json()["breaker"]["state"] == "closed"

        res6 = client.post(
            "/v1/chat/completions",
            json={"model": "dual-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res6.status_code == 200
        assert res6.headers["x-orchestra-backend"] == "fast-node"

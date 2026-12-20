"""Safe-by-default exposure: simulate-failure and /metrics gating, breaker config."""

from __future__ import annotations

from fastapi.testclient import TestClient

import orchestra.storage as storage_pkg
from orchestra.api.app import create_app
from orchestra.routing.circuit_breaker import CircuitState
from orchestra.storage import __all__ as storage_all
from tests.conftest import make_settings

SIM = "/v1/backends/m/b1/simulate-failure"


def _client(**kw) -> TestClient:
    return TestClient(create_app(make_settings(**kw)))


def test_simulate_failure_disabled_by_default_returns_404():
    with _client(enable_simulate_failure=False) as c:
        assert c.post(SIM, json={"failed": True}).status_code == 404


def test_simulate_failure_disabled_even_with_valid_key():
    with _client(enable_simulate_failure=False, api_keys="k1") as c:
        r = c.post(SIM, json={"failed": True}, headers={"Authorization": "Bearer k1"})
        assert r.status_code == 404


def test_simulate_failure_enabled_still_requires_key_when_auth_on():
    with _client(enable_simulate_failure=True, api_keys="k1") as c:
        assert c.post(SIM, json={"failed": True}).status_code == 401
        assert c.post(SIM, json={"failed": True}, headers={"X-API-Key": "bad"}).status_code == 401


def test_settings_default_is_safe():
    from orchestra.config.settings import Settings

    s = Settings()
    assert s.enable_simulate_failure is False
    assert s.metrics_public is False
    assert s.host == "127.0.0.1"


def test_metrics_requires_key_when_auth_on():
    with _client(api_keys="k1", metrics_public=False) as c:
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"Authorization": "Bearer k1"}).status_code == 200
        assert c.get("/metrics", headers={"X-API-Key": "k1"}).status_code == 200


def test_metrics_blocks_non_loopback_without_keys():
    # Starlette's TestClient reports client host "testclient": a non-loopback peer.
    with _client(api_keys="", metrics_public=False) as c:
        r = c.get("/metrics")
        assert r.status_code == 401
        assert "loopback" in r.json()["error"]["message"]


def test_metrics_allows_loopback_without_keys():
    app = create_app(make_settings(api_keys="", metrics_public=False))
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        assert c.get("/metrics").status_code == 200


def test_metrics_public_flag_opens_metrics():
    with _client(api_keys="", metrics_public=True) as c:
        assert c.get("/metrics").status_code == 200


def test_breaker_settings_are_wired_from_config():
    app = create_app(make_settings(breaker_failure_threshold=2, breaker_recovery_timeout_s=0.01))
    with TestClient(app):
        br = app.state.orchestra.breakers.for_key("m:b1")
        assert br.failure_threshold == 2
        assert br.recovery_timeout_s == 0.01
        br.on_failure()
        assert br.state == CircuitState.CLOSED
        br.on_failure()
        assert br.state == CircuitState.OPEN


def test_storage_all_exports_resolve():
    for name in storage_all:
        assert hasattr(storage_pkg, name), name

"""Gateway API tests: OpenAI-compatible chat completions, models, health, metrics.

Runs the real FastAPI app against the in-memory registry + MockAdapter, so no GPU
or network is required.
"""

from __future__ import annotations

import json

# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #


def test_health_live(test_client):
    r = test_client.get("/health/live")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_ready(test_client):
    r = test_client.get("/health/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["checks"]["ready"] is True
    assert body["checks"]["storage"] is True
    assert body["checks"]["registry"] is True
    assert body["checks"]["scheduler"] is True
    assert body["checks"]["models_registered"] >= 1


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def test_list_models(test_client):
    r = test_client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data) >= 1
    ids = {m["id"] for m in data}
    assert "mock-model" in ids
    # OpenAI shape
    for m in data:
        assert m["object"] == "model"
        assert "created" in m
        assert "engine" in m
        assert "capabilities" in m


# --------------------------------------------------------------------------- #
# Chat completions — non-streaming
# --------------------------------------------------------------------------- #


def test_chat_completions_non_stream(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "mock-model"
    assert len(body["choices"]) == 1
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "MOCK_RESPONSE"
    assert body["usage"]["total_tokens"] >= 1
    assert r.headers.get("X-Request-Id")


def test_chat_completions_with_max_tokens(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.7,
        },
    )
    assert r.status_code == 200, r.text


def test_chat_completions_missing_model(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert r.status_code == 422


def test_chat_completions_empty_messages(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": []},
    )
    assert r.status_code == 422


def test_chat_completions_model_not_found(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 404, r.text
    body = r.json()
    assert body["error"]["code"] == "model_not_found"


def test_chat_completions_context_length_exceeded(test_client):
    # mock-model max_context_tokens = 8192; estimate ~4 chars/token.
    # Send > 32768 chars to exceed.
    long_msg = "x" * 40000
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": long_msg}]},
    )
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["error"]["code"] == "context_length_exceeded"


# --------------------------------------------------------------------------- #
# Chat completions — streaming
# --------------------------------------------------------------------------- #


def test_chat_completions_stream(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    text = r.text
    assert "[DONE]" in text
    # First chunk should carry the role.
    lines = [l for l in text.splitlines() if l.startswith("data: ")]
    first = json.loads(lines[0][6:])
    assert first["choices"][0]["delta"].get("role") == "assistant"
    # Reconstruct content from deltas (skip [DONE] and usage-only chunks).
    chunks = []
    for l in lines:
        payload = l[6:]
        if payload == "[DONE]":
            continue
        obj = json.loads(payload)
        delta = obj.get("choices", [{}])[0].get("delta", {}) if obj.get("choices") else {}
        c = delta.get("content", "")
        if c:
            chunks.append(c)
    content = "".join(chunks)
    assert content.strip()


# --------------------------------------------------------------------------- #
# Error: unhealthy backend -> 503
# --------------------------------------------------------------------------- #


def test_no_backend_available_when_all_unhealthy(test_client):
    from orchestra.registry.models import Availability, HealthStatus

    st = test_client.app.state.orchestra
    storage = st.storage
    model = storage._models.get("mock-model")  # MemoryStorage fixture
    assert model is not None, "mock-model should be registered"
    for b in model.backends:
        b.health = HealthStatus.UNHEALTHY
        b.availability = Availability.UNAVAILABLE

    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 503, r.text
    body = r.json()
    assert body["error"]["code"] == "no_backend_available"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_metrics_endpoint(test_client):
    r = test_client.get("/metrics")
    assert r.status_code == 200
    text = r.text
    assert "orchestra_requests_total" in text
    assert "orchestra_request_duration_seconds" in text
    assert "orchestra_in_flight" in text
    assert "orchestra_queue_depth" in text


# --------------------------------------------------------------------------- #
# Auth (disabled by default in fixture)
# --------------------------------------------------------------------------- #


def test_auth_disabled_by_default(test_client):
    r = test_client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200

"""Adapter tests incl. validation against protocol-compatible mock servers."""

from __future__ import annotations

import httpx
import pytest

from orchestra.adapters.mock import MockAdapter
from orchestra.adapters.sglang import SGLangAdapter
from orchestra.adapters.vllm import VLLMAdapter
from orchestra.core.errors import BackendUnavailableError
from orchestra.core.models import ChatCompletionRequest, ChatMessage
from orchestra.registry.models import HealthStatus
from tests.mock_backend import build_mock_engine_app


def _req(stream=False):
    return ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="hi")], stream=stream)


def _asgi(adapter, app):
    adapter._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=adapter.endpoint)
    return adapter


# --------------------------- MockAdapter --------------------------- #
async def test_mock_generate_and_stream():
    a = MockAdapter(response_text="one two three")
    resp = await a.generate(_req(), request_id="r")
    assert resp.choices[0].message.content == "one two three"
    assert resp.usage.total_tokens >= 1

    chunks = [c async for c in a.stream(_req(stream=True), request_id="r")]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-1].usage is not None  # usage chunk
    assert any(c.choices and c.choices[0].finish_reason == "stop" for c in chunks)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert "one" in text and "three" in text


async def test_mock_fail():
    a = MockAdapter(fail=True)
    assert await a.health() == HealthStatus.UNHEALTHY
    with pytest.raises(BackendUnavailableError):
        await a.generate(_req(), request_id="r")


async def test_mock_metrics_real_not_fabricated():
    a = MockAdapter()
    await a.generate(_req(), request_id="r")
    m = await a.metrics()
    assert m.health == HealthStatus.HEALTHY
    assert m.kv_cache_usage is None  # mock does not invent cache telemetry
    assert m.raw["requests_total"] == 1


# --------------------------- vLLM adapter --------------------------- #
async def test_vllm_against_mock_server():
    app = build_mock_engine_app("vllm")
    a = _asgi(VLLMAdapter(endpoint="http://vllm-test", backend_id="v1", backend_model="Qwen/Qwen2.5-7B-Instruct"), app)
    assert await a.health() == HealthStatus.HEALTHY
    models = await a.discover_models()
    assert models and models[0].model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert models[0].max_context_tokens == 32768

    resp = await a.generate(_req(), request_id="r")
    assert resp.choices[0].message.content == "hello from mock"

    chunks = [c async for c in a.stream(_req(stream=True), request_id="r")]
    assert any(c.choices and c.choices[0].delta.content == "hello" for c in chunks)
    assert chunks[-1].usage is not None

    metrics = await a.metrics()
    assert metrics.health == HealthStatus.HEALTHY
    assert metrics.num_running == 3
    assert metrics.num_waiting == 2
    assert metrics.kv_cache_usage == pytest.approx(0.55)
    assert metrics.prefix_cache_hit_rate == pytest.approx(0.27)
    assert metrics.generation_throughput_toks_per_s == pytest.approx(88.8)
    await a.aclose()


async def test_vllm_backend_failure_normalized():
    app = build_mock_engine_app("vllm", fail=True)
    a = _asgi(VLLMAdapter(endpoint="http://vllm-test", backend_id="v1"), app)
    assert await a.health() == HealthStatus.UNHEALTHY
    with pytest.raises(BackendUnavailableError):
        await a.generate(_req(), request_id="r")
    await a.aclose()


async def test_vllm_metrics_unknown_when_endpoint_missing():
    # metrics endpoint returns non-prom -> raw available flag false, values None
    app = build_mock_engine_app("vllm", metrics_text="not prom")
    a = _asgi(VLLMAdapter(endpoint="http://vllm-test", backend_id="v1"), app)
    m = await a.metrics()
    assert m.kv_cache_usage is None
    assert m.prefix_cache_hit_rate is None
    await a.aclose()


# --------------------------- SGLang adapter --------------------------- #
async def test_sglang_against_mock_server():
    app = build_mock_engine_app("sglang")
    a = _asgi(SGLangAdapter(endpoint="http://sglang-test", backend_id="s1", backend_model="Qwen/Qwen2.5-7B-Instruct"), app)
    assert await a.health() == HealthStatus.HEALTHY
    models = await a.discover_models()
    assert models and models[0].model_id == "Qwen/Qwen2.5-7B-Instruct"

    resp = await a.generate(_req(), request_id="r")
    assert resp.choices[0].message.content == "hello from mock"

    chunks = [c async for c in a.stream(_req(stream=True), request_id="r")]
    assert any(c.choices and c.choices[0].delta.content == "hello" for c in chunks)

    metrics = await a.metrics()
    assert metrics.num_running == 2
    assert metrics.num_waiting == 1
    assert metrics.kv_cache_usage == pytest.approx(0.42)
    assert metrics.prefix_cache_hit_rate == pytest.approx(0.31)
    assert metrics.generation_throughput_toks_per_s == pytest.approx(123.4)
    await a.aclose()

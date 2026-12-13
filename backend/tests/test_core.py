"""Core schema + errors + prometheus tests."""

from __future__ import annotations

import pytest

from orchestra.adapters.prometheus import first_value, parse_prometheus, sum_value
from orchestra.core.errors import ContextLengthExceededError, OrchestraError
from orchestra.core.models import ChatCompletionRequest, ChatMessage
from orchestra.registry.models import Capability, ModelInfo


def test_chat_request_requires_messages():
    with pytest.raises(ValueError):
        ChatCompletionRequest(model="m", messages=[])


def test_chat_request_min_validation():
    with pytest.raises(ValueError):
        ChatCompletionRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 5.0})


def test_prompt_estimation_and_payload():
    req = ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="a" * 40)], max_tokens=10)
    assert req.estimated_prompt_chars() == 40
    payload = req.to_backend_payload(model_override="backend", stream=False)
    assert payload["model"] == "backend"
    assert payload["max_tokens"] == 10
    assert "x_orchestra_foo" not in payload


def test_effective_max_tokens_alias():
    req = ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="x")], max_completion_tokens=7)
    assert req.effective_max_tokens() == 7


def test_error_serialization():
    e = ContextLengthExceededError("too long", request_id="r1")
    d = e.to_dict()
    assert d["type"] == "context_length_exceeded"
    assert d["request_id"] == "r1"
    assert isinstance(e, OrchestraError)
    assert e.http_status == 400


def test_model_capabilities():
    m = ModelInfo(model_id="x", capabilities={Capability.STREAMING})
    assert m.supports(Capability.STREAMING)
    assert not m.supports(Capability.VISION)


def test_prometheus_parser():
    text = """
# HELP vllm:num_requests_running running
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 3
vllm:gpu_cache_usage_perc{model="qwen"} 0.55
vllm:gpu_cache_usage_perc{model="other"} 0.10
some_counter_total 100
weird NaN
not a sample line
"""
    m = parse_prometheus(text)
    assert first_value(m, "vllm:num_requests_running") == 3.0
    assert sum_value(m, "vllm:gpu_cache_usage_perc") == pytest.approx(0.65)
    assert first_value(m, "some_counter_total") == 100.0
    assert "weird" not in m
    assert first_value(m, "missing") is None

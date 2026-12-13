"""Inference adapters."""

from orchestra.adapters.base import BackendMetrics, InferenceAdapter
from orchestra.adapters.mock import MockAdapter
from orchestra.adapters.sglang import SGLangAdapter
from orchestra.adapters.vllm import VLLMAdapter
from orchestra.registry.models import Engine

__all__ = ["BackendMetrics", "InferenceAdapter", "MockAdapter", "SGLangAdapter", "VLLMAdapter", "build_adapter"]


def build_adapter(engine: Engine, *, endpoint: str, backend_id: str, api_key: str | None = None,
                  backend_model: str | None = None, timeout: float = 120.0) -> InferenceAdapter:
    if engine == Engine.MOCK:
        return MockAdapter(endpoint=endpoint, backend_id=backend_id, api_key=api_key,
                           backend_model=backend_model, timeout=timeout)
    if engine == Engine.VLLM:
        return VLLMAdapter(endpoint=endpoint, backend_id=backend_id, api_key=api_key,
                           backend_model=backend_model, timeout=timeout)
    if engine == Engine.SGLANG:
        return SGLangAdapter(endpoint=endpoint, backend_id=backend_id, api_key=api_key,
                             backend_model=backend_model, timeout=timeout)
    if engine == Engine.OLLAMA:
        from orchestra.adapters.ollama import OllamaAdapter

        return OllamaAdapter(endpoint=endpoint, backend_id=backend_id, api_key=api_key,
                             backend_model=backend_model, timeout=timeout)
    raise ValueError(f"unknown engine: {engine}")

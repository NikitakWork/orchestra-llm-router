"""Common adapter interface. Engine-specific logic lives ONLY inside adapters.

Every adapter translates between ORCHESTRA's unified schema and a concrete
inference engine, normalizes errors, preserves streaming semantics, and exposes
backend metrics. Nothing engine-specific leaks past this boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from orchestra.core.models import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse
from orchestra.registry.models import Engine, HealthStatus, ModelInfo


class BackendMetrics(BaseModel):
    """Normalized backend metrics. Unknown values are None — never fabricated."""

    model_config = ConfigDict(extra="allow")

    # availability / load
    health: HealthStatus = HealthStatus.UNKNOWN
    num_running: int | None = None
    num_waiting: int | None = None
    # cache observability (engine-native where available)
    kv_cache_usage: float | None = None  # 0..1
    prefix_cache_hit_rate: float | None = None  # 0..1
    # throughput
    generation_throughput_toks_per_s: float | None = None
    prompt_throughput_toks_per_s: float | None = None
    # raw prometheus text / json payloads (truncated by caller if needed)
    raw: dict[str, Any] = Field(default_factory=dict)
    source: str | None = None  # which engine endpoint produced this


class InferenceAdapter(ABC):
    """Abstract async adapter to a single inference backend instance."""

    engine: Engine

    def __init__(self, *, endpoint: str, backend_id: str, api_key: str | None = None,
                 backend_model: str | None = None, timeout: float = 120.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.backend_id = backend_id
        self.api_key = api_key
        self.backend_model = backend_model
        self.timeout = timeout

    # --- capability / discovery ---
    @abstractmethod
    async def health(self) -> HealthStatus: ...

    @abstractmethod
    async def discover_models(self) -> list[ModelInfo]: ...

    # --- inference ---
    @abstractmethod
    async def generate(self, request: ChatCompletionRequest, *, request_id: str,
                       model_name: str | None = None) -> ChatCompletionResponse: ...

    @abstractmethod
    def stream(self, request: ChatCompletionRequest, *, request_id: str,
               model_name: str | None = None) -> AsyncIterator[ChatCompletionChunk]: ...

    # --- metrics ---
    @abstractmethod
    async def metrics(self) -> BackendMetrics: ...

    # --- lifecycle ---
    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None

"""Ollama adapter (optional extra; NOT required by the spec).

Ollama exposes an OpenAI-compatible surface at ``/v1`` and a native API at
``/api``. It does not emit Prometheus metrics, so ``metrics()`` reports
``available=False`` rather than inventing numbers. Used for real local smoke
tests when Ollama is running with already-downloaded models; no weights are
downloaded automatically.
"""

from __future__ import annotations

from typing import Any

import httpx

from orchestra.adapters.base import BackendMetrics
from orchestra.adapters.openai_compat import OpenAICompatAdapter
from orchestra.registry.models import Capability, Engine, HealthStatus, Modality, ModelInfo, Quantization


class OllamaAdapter(OpenAICompatAdapter):
    engine = Engine.OLLAMA

    def __init__(self, **kwargs: Any) -> None:
        # Ollama's OpenAI-compatible endpoints live under /v1.
        endpoint = kwargs.get("endpoint", "").rstrip("/")
        if endpoint.endswith("/v1"):
            root = endpoint[:-3].rstrip("/")
            kwargs["endpoint"] = endpoint
        else:
            root = endpoint
            kwargs["endpoint"] = f"{endpoint}/v1"
        super().__init__(**kwargs)
        self._root = root

    @property
    def chat_url(self) -> str:
        # base_url already ends with /v1
        return "/chat/completions"

    async def health(self) -> HealthStatus:
        try:
            url = f"{self._root}/" if self._root else "/"
            resp = await self._client.get(url, timeout=5.0)
            return HealthStatus.HEALTHY if resp.status_code == 200 else HealthStatus.DEGRADED
        except httpx.HTTPError:
            return HealthStatus.UNHEALTHY

    async def discover_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []
        try:
            resp = await self._client.get("/models", headers=self._headers())
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except (httpx.HTTPError, ValueError):
            return models
        for item in data:
            mid = item.get("id") or item.get("name")
            if not mid:
                continue
            models.append(
                ModelInfo(
                    model_id=mid,
                    engine=Engine.OLLAMA,
                    capabilities={Capability.STREAMING},
                    modalities={Modality.TEXT},
                    quantization=Quantization.UNKNOWN,
                    backends=[],
                )
            )
        return models

    async def metrics(self) -> BackendMetrics:
        return BackendMetrics(health=await self.health(), source="ollama", raw={"available": False})

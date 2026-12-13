"""SGLang adapter.

Integrates SGLang's official OpenAI-compatible server:
  POST /v1/chat/completions   (SSE streaming when stream=true)
  GET  /v1/models
  GET  /health  (+ /health_generate)
  GET  /metrics               (Prometheus; requires --enable-metrics on SGLang)
  GET  /get_model_info        (model discovery detail)

Absent metrics are reported as None, never fabricated. Engine-specifics stay
inside this adapter.
"""

from __future__ import annotations

import httpx

from orchestra.adapters.base import BackendMetrics
from orchestra.adapters.openai_compat import OpenAICompatAdapter, fetch_prometheus
from orchestra.adapters.prometheus import first_value, parse_prometheus, sum_value
from orchestra.registry.models import Capability, Engine, HealthStatus, Modality, ModelInfo, Quantization

SGLANG_METRIC_NAMES = {
    "num_running": ("sglang:num_running_reqs",),
    "num_waiting": ("sglang:num_queue_reqs",),
    "kv_cache_usage": ("sglang:token_usage",),
    "prefix_cache_hit_rate": ("sglang:cache_hit_rate",),
    "gen_throughput": ("sglang:gen_throughput",),
    "prompt_throughput": ("sglang:prompt_throughput",),
}


class SGLangAdapter(OpenAICompatAdapter):
    engine = Engine.SGLANG

    async def health(self) -> HealthStatus:
        try:
            resp = await self._client.get("/health", headers=self._headers())
            if resp.status_code == 200:
                return HealthStatus.HEALTHY
            # 5xx / 503 means the backend is not serving; unhealthy.
            if resp.status_code >= 500:
                return HealthStatus.UNHEALTHY
            return HealthStatus.DEGRADED
        except httpx.HTTPError:
            return HealthStatus.UNHEALTHY

    async def discover_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []
        try:
            resp = await self._client.get("/v1/models", headers=self._headers())
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except (httpx.HTTPError, ValueError):
            data = []
        for item in data:
            mid = item.get("id") or item.get("name")
            if not mid:
                continue
            models.append(
                ModelInfo(
                    model_id=mid,
                    version=str(item.get("version", "unknown")),
                    engine=Engine.SGLANG,
                    capabilities={Capability.STREAMING, Capability.PREFIX_CACHE},
                    modalities={Modality.TEXT},
                    max_context_tokens=int(item.get("max_model_len") or item.get("context_length") or 8192),
                    quantization=Quantization.UNKNOWN,
                    backends=[],
                )
            )
        if models:
            return models
        # Fall back to /get_model_info
        try:
            resp = await self._client.get("/get_model_info", headers=self._headers())
            resp.raise_for_status()
            info = resp.json()
            mid = info.get("model_path") or info.get("model_name") or info.get("id")
            if mid:
                models.append(
                    ModelInfo(
                        model_id=mid,
                        engine=Engine.SGLANG,
                        capabilities={Capability.STREAMING, Capability.PREFIX_CACHE},
                        max_context_tokens=int(
                            info.get("max_total_num_tokens") or info.get("context_length") or 8192
                        ),
                        backends=[],
                    )
                )
        except (httpx.HTTPError, ValueError):
            pass
        return models

    async def metrics(self) -> BackendMetrics:
        health = await self.health()
        try:
            text = await fetch_prometheus(self._client, "/metrics", self._headers())
        except Exception:  # noqa: BLE001 - metrics endpoint is optional; never fail on telemetry
            return BackendMetrics(health=health, source="sglang:/metrics", raw={"available": False})
        m = parse_prometheus(text)
        kv = first_value(m, *SGLANG_METRIC_NAMES["kv_cache_usage"])
        prefix = first_value(m, *SGLANG_METRIC_NAMES["prefix_cache_hit_rate"])
        return BackendMetrics(
            health=health,
            num_running=_int(first_value(m, *SGLANG_METRIC_NAMES["num_running"])),
            num_waiting=_int(first_value(m, *SGLANG_METRIC_NAMES["num_waiting"])),
            kv_cache_usage=_clamp01(kv),
            prefix_cache_hit_rate=_clamp01(prefix),
            generation_throughput_toks_per_s=first_value(m, *SGLANG_METRIC_NAMES["gen_throughput"]),
            prompt_throughput_toks_per_s=first_value(m, *SGLANG_METRIC_NAMES["prompt_throughput"]),
            raw={
                "prompt_tokens_total": sum_value(m, "sglang:prompt_tokens_total"),
                "generation_tokens_total": sum_value(m, "sglang:generation_tokens_total"),
                "metric_families": sorted(m.keys())[:50],
            },
            source="sglang:/metrics",
        )


def _int(v: float | None) -> int | None:
    return int(v) if v is not None else None


def _clamp01(v: float | None) -> float | None:
    if v is None:
        return None
    if v > 1.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))

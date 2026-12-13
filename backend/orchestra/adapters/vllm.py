"""vLLM adapter.

Integrates vLLM's official OpenAI-compatible server:
  POST /v1/chat/completions   (SSE streaming when stream=true)
  GET  /v1/models
  GET  /health
  GET  /metrics               (Prometheus)

Metric names follow vLLM's exposition; absent metrics are reported as None,
never fabricated. Engine-specifics stay inside this adapter.
"""

from __future__ import annotations

import httpx

from orchestra.adapters.base import BackendMetrics
from orchestra.adapters.openai_compat import OpenAICompatAdapter, fetch_prometheus
from orchestra.adapters.prometheus import first_value, parse_prometheus, sum_value
from orchestra.registry.models import Capability, Engine, HealthStatus, Modality, ModelInfo, Quantization

VLLM_METRIC_NAMES = {
    "num_running": ("vllm:num_requests_running",),
    "num_waiting": ("vllm:num_requests_waiting", "vllm:num_requests_swapped"),
    "kv_cache_usage": ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc", "vllm:cpu_cache_usage_perc"),
    "prefix_cache_hit_rate": (
        "vllm:gpu_prefix_cache_hit_rate",
        "vllm:prefix_cache_hit_rate",
        "vllm:cpu_prefix_cache_hit_rate",
    ),
    "gen_throughput": ("vllm:avg_generation_throughput_toks_per_s",),
    "prompt_throughput": ("vllm:avg_prompt_throughput_toks_per_s",),
}


class VLLMAdapter(OpenAICompatAdapter):
    engine = Engine.VLLM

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
        try:
            resp = await self._client.get("/v1/models", headers=self._headers())
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except (httpx.HTTPError, ValueError):
            return []
        models: list[ModelInfo] = []
        for item in data:
            mid = item.get("id") or item.get("name")
            if not mid:
                continue
            max_len = item.get("max_model_len") or item.get("context_length") or 8192
            models.append(
                ModelInfo(
                    model_id=mid,
                    version=str(item.get("version", "unknown")),
                    engine=Engine.VLLM,
                    capabilities={Capability.STREAMING, Capability.PREFIX_CACHE},
                    modalities={Modality.TEXT},
                    max_context_tokens=int(max_len),
                    quantization=Quantization.UNKNOWN,
                    backends=[],
                )
            )
        return models

    async def metrics(self) -> BackendMetrics:
        health = await self.health()
        try:
            text = await fetch_prometheus(self._client, "/metrics", self._headers())
        except Exception:  # noqa: BLE001 - metrics endpoint is optional; never fail on telemetry
            return BackendMetrics(health=health, source="vllm:/metrics", raw={"available": False})
        m = parse_prometheus(text)
        kv = first_value(m, *VLLM_METRIC_NAMES["kv_cache_usage"])
        prefix = first_value(m, *VLLM_METRIC_NAMES["prefix_cache_hit_rate"])
        return BackendMetrics(
            health=health,
            num_running=_int(first_value(m, *VLLM_METRIC_NAMES["num_running"])),
            num_waiting=_int(first_value(m, *VLLM_METRIC_NAMES["num_waiting"])),
            kv_cache_usage=_clamp01(kv),
            prefix_cache_hit_rate=_clamp01(prefix),
            generation_throughput_toks_per_s=first_value(m, *VLLM_METRIC_NAMES["gen_throughput"]),
            prompt_throughput_toks_per_s=first_value(m, *VLLM_METRIC_NAMES["prompt_throughput"]),
            raw={
                "prompt_tokens_total": sum_value(m, "vllm:prompt_tokens_total"),
                "generation_tokens_total": sum_value(m, "vllm:generation_tokens_total"),
                "request_success_total": sum_value(m, "vllm:request_success_total"),
                "metric_families": sorted(m.keys())[:50],
            },
            source="vllm:/metrics",
        )


def _int(v: float | None) -> int | None:
    return int(v) if v is not None else None


def _clamp01(v: float | None) -> float | None:
    if v is None:
        return None
    # vLLM hit-rate metrics are 0..1; cache usage percentages are 0..100 in some builds.
    if v > 1.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))

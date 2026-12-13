"""Deterministic model + backend router.

No LLM classifier. Selection is based on request metadata, model capabilities and
measured backend conditions. Produces a ``RoutingDecision`` with explanation and
logs it (decision logging). Returns ordered candidate backends for failover.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from orchestra.core.errors import ContextLengthExceededError, ModelNotFoundError, NoBackendAvailableError
from orchestra.core.models import ChatCompletionRequest
from orchestra.registry.models import (
    Availability,
    BackendInstance,
    Capability,
    HealthStatus,
    ModelInfo,
)
from orchestra.registry.registry import ModelRegistry
from orchestra.routing.circuit_breaker import CircuitBreakerRegistry

_CHARS_PER_TOKEN = 4  # conservative rough estimate; not a real tokenizer


class RoutingPolicy(str, Enum):
    CAPABILITY = "capability"
    LOAD = "load"
    LATENCY = "latency"
    COST = "cost"
    FAIRNESS = "fairness"
    HEALTH = "health"
    HEALTH_LOAD = "health_load"


@dataclass
class SelectedBackend:
    model: ModelInfo
    backend: BackendInstance
    score: float


@dataclass
class RoutingDecision:
    request_id: str
    model_id: str
    version: str
    backend_id: str
    engine: str
    policy: str
    score: float
    explanation: list[str] = field(default_factory=list)
    candidates_considered: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "model_id": self.model_id,
            "version": self.version,
            "backend_id": self.backend_id,
            "engine": self.engine,
            "policy": self.policy,
            "score": self.score,
            "explanation": self.explanation,
            "candidates_considered": self.candidates_considered,
            "rejected": self.rejected,
            "ts": self.ts,
        }


def _required_capabilities(request: ChatCompletionRequest) -> set[Capability]:
    req: set[Capability] = set()
    if request.stream:
        req.add(Capability.STREAMING)
    if request.tools:
        req.add(Capability.TOOL_CALLING)
    rf = request.response_format
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
        req.add(Capability.JSON_MODE)
    # vision detection
    for m in request.messages:
        if isinstance(m.content, list):
            for part in m.content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                    req.add(Capability.VISION)
                    break
    return req


def _estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    return max(1, request.estimated_prompt_chars() // _CHARS_PER_TOKEN)


class Router:
    def __init__(
        self,
        registry: ModelRegistry,
        breakers: CircuitBreakerRegistry,
        *,
        policy: RoutingPolicy = RoutingPolicy.HEALTH_LOAD,
        inflight_fn: Callable[[str], int] | None = None,
        latency_fn: Callable[[str], float | None] | None = None,
        request_count_fn: Callable[[str], int] | None = None,
        default_model: str = "",
    ) -> None:
        self.registry = registry
        self.breakers = breakers
        self.policy = policy
        self.inflight_fn = inflight_fn or (lambda _backend_key: 0)
        self.latency_fn = latency_fn or (lambda _backend_key: None)
        self.request_count_fn = request_count_fn or (lambda _backend_key: 0)
        self.default_model = default_model

    def set_policy(self, policy: RoutingPolicy) -> None:
        self.policy = policy

    async def select(self, request: ChatCompletionRequest, *, request_id: str) -> list[SelectedBackend]:
        model_id = request.model or self.default_model
        if model_id == "auto":
            model_id = await self._auto_model(request)
        model = await self.registry.get_model(model_id)
        if model is None:
            raise ModelNotFoundError(f"model '{model_id}' not found", request_id=request_id)

        required = _required_capabilities(request)
        missing = required - model.capabilities
        rejected: list[dict] = []
        explanation: list[str] = []

        if missing:
            rejected.append({"reason": "missing_capability", "missing": sorted(c.value for c in missing)})
            raise NoBackendAvailableError(
                f"model '{model_id}' lacks required capabilities: {sorted(c.value for c in missing)}",
                request_id=request_id,
                details={"rejected": rejected},
            )

        # context limit check (conservative rough estimate + requested output)
        prompt_tokens = _estimate_prompt_tokens(request)
        out_tokens = request.effective_max_tokens() or 0
        if prompt_tokens + out_tokens > model.max_context_tokens:
            raise ContextLengthExceededError(
                f"estimated tokens {prompt_tokens + out_tokens} exceed max_context_tokens {model.max_context_tokens}",
                request_id=request_id,
                details={
                    "estimated_prompt_tokens": prompt_tokens,
                    "requested_output_tokens": out_tokens,
                    "max_context_tokens": model.max_context_tokens,
                },
            )

        if model.availability == Availability.UNAVAILABLE:
            raise NoBackendAvailableError(f"model '{model_id}' is unavailable", request_id=request_id)

        candidates_considered: list[str] = []
        scored: list[SelectedBackend] = []
        for backend in model.backends:
            key = f"{model.model_id}:{backend.id}"
            candidates_considered.append(backend.id)
            if backend.availability == Availability.UNAVAILABLE:
                rejected.append({"backend": backend.id, "reason": "unavailable"})
                continue
            if backend.health == HealthStatus.UNHEALTHY:
                rejected.append({"backend": backend.id, "reason": "unhealthy"})
                continue
            if not self.breakers.for_key(key).allow():
                rejected.append({"backend": backend.id, "reason": "circuit_open"})
                continue
            score = self._score(model, backend, key)
            scored.append(SelectedBackend(model=model, backend=backend, score=score))

        if not scored:
            raise NoBackendAvailableError(
                f"no healthy backend available for model '{model_id}'",
                request_id=request_id,
                details={"rejected": rejected, "candidates": candidates_considered},
            )

        scored.sort(key=lambda s: s.score, reverse=True)
        chosen = scored[0]
        explanation = self._explain(chosen, required, prompt_tokens)
        decision = RoutingDecision(
            request_id=request_id,
            model_id=model.model_id,
            version=model.version,
            backend_id=chosen.backend.id,
            engine=chosen.backend.engine.value,
            policy=self.policy.value,
            score=chosen.score,
            explanation=explanation,
            candidates_considered=candidates_considered,
            rejected=rejected,
        )
        try:
            await self.registry.storage.record_decision(decision.to_dict())
        except Exception:  # noqa: BLE001, S110 - decision logging must never break routing
            pass
        return scored

    async def _auto_model(self, request: ChatCompletionRequest) -> str:
        models = await self.registry.list_models()
        required = _required_capabilities(request)
        prompt_tokens = _estimate_prompt_tokens(request)
        out = request.effective_max_tokens() or 0
        viable = [
            m
            for m in models
            if required <= m.capabilities
            and m.availability != Availability.UNAVAILABLE
            and m.backends
            and prompt_tokens + out <= m.max_context_tokens
        ]
        if not viable:
            raise NoBackendAvailableError("no model satisfies request requirements for model='auto'")
        # Cheapest healthy backend cost, then shortest-context, then highest throughput, then model_id.
        def _auto_key(m: ModelInfo) -> tuple[float, int, float, str]:
            costs = [
                b.cost_per_1k_completion_tokens
                for b in m.backends
                if b.cost_per_1k_completion_tokens is not None and b.health != HealthStatus.UNHEALTHY
            ]
            min_cost = min(costs) if costs else float("inf")
            tps = (m.performance.tokens_per_sec or 0.0) if m.performance else 0.0
            return (min_cost, m.max_context_tokens, -tps, m.model_id)

        viable.sort(key=_auto_key)
        return viable[0].model_id

    def _score(self, model: ModelInfo, backend: BackendInstance, key: str) -> float:
        weight = max(backend.weight, 1e-6)
        health = {HealthStatus.HEALTHY: 1.0, HealthStatus.UNKNOWN: 0.75, HealthStatus.DEGRADED: 0.5}.get(
            backend.health, 0.0
        )
        inflight = self.inflight_fn(key)
        load = 1.0 / (1.0 + inflight + (0.0))  # num_waiting folded in by scheduler via inflight
        concurrency_headroom = 1.0 / (1.0 + inflight / max(backend.concurrency_limit, 1))

        perf = model.performance
        measured_ms = self.latency_fn(key)
        if measured_ms is None:
            prior = backend.metadata.get("prior_latency_ms") if isinstance(backend.metadata, dict) else None
            if isinstance(prior, (int, float)) and prior > 0:
                measured_ms = float(prior)
            elif perf and perf.ttft_ms_p50 is not None:
                measured_ms = float(perf.ttft_ms_p50)
            else:
                measured_ms = 1000.0
        latency = 1.0 / (1.0 + max(measured_ms, 1.0) / 1000.0)

        cost_per_1k = backend.cost_per_1k_completion_tokens
        if cost_per_1k is None:
            cost = 0.5
        else:
            cost = 1.0 / (1.0 + max(cost_per_1k, 0.0))

        req_count = max(0, self.request_count_fn(key))
        fairness = 1.0 / (1.0 + req_count)

        base = weight * health * concurrency_headroom
        p = self.policy
        if p == RoutingPolicy.CAPABILITY:
            score = base
        elif p == RoutingPolicy.LOAD:
            score = base * load
        elif p == RoutingPolicy.LATENCY:
            score = health * concurrency_headroom * latency
        elif p == RoutingPolicy.COST:
            score = health * concurrency_headroom * cost
        elif p == RoutingPolicy.FAIRNESS:
            score = health * concurrency_headroom * fairness
        elif p == RoutingPolicy.HEALTH:
            score = base
        else:  # HEALTH_LOAD
            score = base * (0.5 * load + 0.3 * latency + 0.2 * cost)
        return round(score, 6)

    def _explain(self, chosen: SelectedBackend, required: set[Capability], prompt_tokens: int) -> list[str]:
        b = chosen.backend
        m = chosen.model
        return [
            f"model '{m.model_id}' v{m.version} satisfies required capabilities {sorted(c.value for c in required) or ['none']}",
            f"estimated prompt tokens {prompt_tokens} <= max_context_tokens {m.max_context_tokens}",
            f"backend '{b.id}' engine={b.engine.value} health={b.health.value} availability={b.availability.value}",
            f"policy={self.policy.value} score={chosen.score} weight={b.weight}",
            f"circuit_breaker={self.breakers.for_key(f'{m.model_id}:{b.id}').state.value}",
        ]

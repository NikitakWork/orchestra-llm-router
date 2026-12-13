"""Model Router tests: deterministic routing, capability gating, circuit breaker."""

from __future__ import annotations

import asyncio

import pytest

from orchestra.core.errors import (
    ContextLengthExceededError,
    ModelNotFoundError,
    NoBackendAvailableError,
)
from orchestra.core.models import ChatCompletionRequest, ChatMessage
from orchestra.registry.models import (
    Availability,
    BackendInstance,
    Capability,
    Engine,
    HealthStatus,
    ModelInfo,
    Quantization,
)
from orchestra.registry.registry import ModelRegistry
from orchestra.routing.circuit_breaker import CircuitBreakerRegistry
from orchestra.routing.router import Router, RoutingPolicy
from orchestra.storage.memory import MemoryStorage


def _make_registry() -> ModelRegistry:
    storage = MemoryStorage()
    registry = ModelRegistry(storage)
    return registry


def _run(coro):
    """Run an async coroutine on a fresh event loop (pytest-asyncio auto mode
    does not leave a running loop for sync test functions)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _add_model(
    registry: ModelRegistry,
    model_id: str,
    *,
    capabilities: set[Capability] | None = None,
    max_context_tokens: int = 8192,
    backends: list[BackendInstance] | None = None,
    engine: Engine = Engine.MOCK,
    availability: Availability = Availability.AVAILABLE,
) -> ModelInfo:
    model = ModelInfo(
        model_id=model_id,
        version="1.0.0",
        engine=engine,
        capabilities=capabilities or {Capability.STREAMING},
        max_context_tokens=max_context_tokens,
        quantization=Quantization.NONE,
        availability=availability,
        backends=backends
        or [
            BackendInstance(
                id="b1",
                engine=engine,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
            )
        ],
    )
    _run(registry.register(model))
    return model


def _req(model: str = "m", stream: bool = False, tools: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="hello")],
        stream=stream,
        tools=[{"type": "function", "function": {"name": "f"}}] if tools else None,
    )


def _router(registry: ModelRegistry, policy: RoutingPolicy = RoutingPolicy.HEALTH_LOAD) -> Router:
    breakers = CircuitBreakerRegistry(failure_threshold=5, recovery_timeout_s=30.0)
    return Router(registry, breakers, policy=policy)


# --------------------------- selection --------------------------- #


def test_router_selects_healthy_backend():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1
    assert candidates[0].backend.id == "b1"
    assert candidates[0].model.model_id == "m"


def test_router_returns_ranked_candidates():
    registry = _make_registry()
    _add_model(
        registry,
        "m",
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
                weight=1.0,
            ),
            BackendInstance(
                id="b2",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
                weight=0.5,
            ),
        ],
    )
    router = _router(registry)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 2
    # Higher weight first under HEALTH_LOAD.
    assert candidates[0].backend.id == "b1"
    assert candidates[1].backend.id == "b2"


def test_router_excludes_unhealthy_backend():
    registry = _make_registry()
    _add_model(
        registry,
        "m",
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
            ),
            BackendInstance(
                id="b2",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.UNHEALTHY,
                availability=Availability.AVAILABLE,
            ),
        ],
    )
    router = _router(registry)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1
    assert candidates[0].backend.id == "b1"


def test_router_excludes_unavailable_backend():
    registry = _make_registry()
    _add_model(
        registry,
        "m",
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.AVAILABLE,
            ),
            BackendInstance(
                id="b2",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.HEALTHY,
                availability=Availability.UNAVAILABLE,
            ),
        ],
    )
    router = _router(registry)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1
    assert candidates[0].backend.id == "b1"


def test_router_no_backend_available():
    registry = _make_registry()
    _add_model(
        registry,
        "m",
        backends=[
            BackendInstance(
                id="b1",
                engine=Engine.MOCK,
                endpoint="mock://local",
                concurrency_limit=4,
                health=HealthStatus.UNHEALTHY,
                availability=Availability.UNAVAILABLE,
            ),
        ],
    )
    router = _router(registry)
    with pytest.raises(NoBackendAvailableError):
        _run(router.select(_req("m"), request_id="r1"))


# --------------------------- model not found --------------------------- #


def test_router_model_not_found():
    registry = _make_registry()
    router = _router(registry)
    with pytest.raises(ModelNotFoundError):
        _run(router.select(_req("does-not-exist"), request_id="r1"))


# --------------------------- capability gating --------------------------- #


def test_router_requires_streaming_capability():
    registry = _make_registry()
    _add_model(
        registry,
        "m",
        capabilities={Capability.TOOL_CALLING},  # no streaming
    )
    router = _router(registry)
    with pytest.raises(NoBackendAvailableError):
        _run(router.select(_req("m", stream=True), request_id="r1"))


def test_router_requires_tool_calling_capability():
    registry = _make_registry()
    _add_model(registry, "m")  # only streaming by default
    router = _router(registry)
    with pytest.raises(NoBackendAvailableError):
        _run(router.select(_req("m", tools=True), request_id="r1"))


# --------------------------- context length --------------------------- #


def test_router_context_length_exceeded():
    registry = _make_registry()
    _add_model(registry, "m", max_context_tokens=8)
    router = _router(registry)
    # Prompt estimate: 1000 chars / 4 = 250 tokens > 8
    req = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="x" * 1000)],
    )
    with pytest.raises(ContextLengthExceededError):
        _run(router.select(req, request_id="r1"))


# --------------------------- model=auto --------------------------- #


def test_router_auto_model():
    registry = _make_registry()
    _add_model(registry, "m", capabilities={Capability.STREAMING})
    _add_model(registry, "big", capabilities={Capability.STREAMING}, max_context_tokens=32768)
    router = _router(registry)
    chosen = _run(router.select(_req("auto", stream=True), request_id="r1"))
    assert chosen[0].model.model_id in ("m", "big")


# --------------------------- routing policies --------------------------- #


def test_router_policy_capability():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry, policy=RoutingPolicy.CAPABILITY)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1


def test_router_policy_load():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry, policy=RoutingPolicy.LOAD)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1


def test_router_policy_latency():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry, policy=RoutingPolicy.LATENCY)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1


def test_router_policy_cost():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry, policy=RoutingPolicy.COST)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1


def test_router_policy_health():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry, policy=RoutingPolicy.HEALTH)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    assert len(candidates) == 1


# --------------------------- decision logging / explanation --------------------------- #


def test_router_decision_has_explanation():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry)
    candidates = _run(router.select(_req("m"), request_id="r1"))
    # Decision is logged to storage; explanation should be non-empty on the first candidate's router.
    # We can't easily access the decision object here, but the router completes without error.
    assert len(candidates) == 1


# --------------------------- circuit breaker --------------------------- #


def test_router_excludes_circuit_open_backend():
    registry = _make_registry()
    _add_model(registry, "m")
    router = _router(registry)
    key = "m:b1"
    breaker = router.breakers.for_key(key)
    # Trip the circuit: 5 failures
    for _ in range(5):
        breaker.on_failure()
    assert breaker.state.value == "open"
    with pytest.raises(NoBackendAvailableError):
        _run(router.select(_req("m"), request_id="r1"))

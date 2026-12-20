"""HTTP routes: OpenAI-compatible gateway + health + metrics."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from orchestra.api.auth import require_auth, require_metrics_access
from orchestra.core.errors import (
    AdapterError,
    BackendUnavailableError,
    ModelNotFoundError,
    NoBackendAvailableError,
    OrchestraError,
    PerUserLimitExceededError,
    QueueFullError,
    TimeoutError_,
    ValidationError,
)
from orchestra.core.models import ChatCompletionRequest, ChatCompletionResponse
from orchestra.observability import metrics as M
from orchestra.registry.models import Availability, HealthStatus, ModelInfo
from orchestra.routing.circuit_breaker import CircuitState
from orchestra.routing.router import RoutingPolicy

router = APIRouter()


def _should_trip_breaker(exc: OrchestraError) -> bool:
    """Only retryable backend/execution failures should trip a circuit breaker.

    Client 4xx errors and local scheduler backpressure/rate limits never open
    the circuit for other users.
    """
    if not exc.retryable:
        return False
    if isinstance(exc, (QueueFullError, PerUserLimitExceededError)):
        return False
    status_code = exc.details.get("status_code") if isinstance(exc.details, dict) else None
    if isinstance(status_code, int) and 400 <= status_code < 500:
        return False
    return isinstance(exc, (AdapterError, TimeoutError_))


def _state(request: Request) -> Any:
    return request.app.state.orchestra


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
@router.get("/health/live")
async def health_live() -> dict:
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    st = _state(request)
    checks = {
        "ready": st.ready,
        "storage": st.storage is not None,
        "registry": st.registry is not None,
        "scheduler": st.scheduler is not None,
    }
    try:
        models = await st.registry.list_models() if st.registry else []
        checks["models_registered"] = len(models)
    except Exception as e:  # noqa: BLE001 - health check must never break routing
        # pragma: no cover
        checks["models_error"] = str(e)
        checks["ready"] = False
    ok = checks["ready"] and checks["storage"] and checks["registry"] and checks["scheduler"]
    return JSONResponse(
        status_code=200 if ok else 503, content={"status": "ready" if ok else "not_ready", "checks": checks}
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@router.get("/v1/models", dependencies=[Depends(require_auth)])
async def list_models(request: Request) -> dict:
    st = _state(request)
    models = await st.registry.list_models()
    data = [
        {
            "id": m.model_id,
            "object": "model",
            "created": int(m.created_at),
            "owned_by": "orchestra",
            "version": m.version,
            "engine": m.engine.value if m.engine else None,
            "capabilities": sorted(c.value for c in m.capabilities),
            "max_context_tokens": m.max_context_tokens,
            "backends": [
                {
                    "id": b.id,
                    "engine": b.engine.value,
                    "backend_model": m.backend_model_name(b),
                    "health": b.health.value,
                    "availability": b.availability.value,
                    "weight": b.weight,
                    "cost_per_1k_completion_tokens": b.cost_per_1k_completion_tokens,
                    "labels": b.labels,
                }
                for b in m.backends
            ],
        }
        for m in models
    ]
    return {"object": "list", "data": data}


class PolicyBody(BaseModel):
    policy: str


@router.put("/v1/router/policy", dependencies=[Depends(require_auth)])
async def set_router_policy(request: Request, body: PolicyBody) -> dict:
    st = _state(request)
    try:
        policy = RoutingPolicy(body.policy)
    except ValueError:
        raise ValidationError(
            f"unknown policy '{body.policy}'",
            details={"allowed": [p.value for p in RoutingPolicy]},
        ) from None
    st.router.set_policy(policy)
    return {"policy": policy.value}


@router.post("/v1/models", dependencies=[Depends(require_auth)], status_code=201)
async def register_model(request: Request, model: ModelInfo) -> dict:
    st = _state(request)
    await st.registry.register(model)
    return {"id": model.model_id, "backends": [b.id for b in model.backends]}


@router.delete("/v1/models/{model_id:path}", dependencies=[Depends(require_auth)])
async def delete_model(request: Request, model_id: str) -> dict:
    st = _state(request)
    if not await st.registry.remove(model_id):
        raise ModelNotFoundError(f"model '{model_id}' not found")
    return {"deleted": model_id}


@router.post("/v1/health/probe", dependencies=[Depends(require_auth)])
async def probe_now(request: Request) -> dict:
    from orchestra.api.app import probe_all_backends

    await probe_all_backends(_state(request))
    return {"status": "probed"}


class SimulateFailureBody(BaseModel):
    failed: bool
    trip_breaker: bool = True


@router.post("/v1/backends/{model_id}/{backend_id}/simulate-failure", dependencies=[Depends(require_auth)])
async def simulate_backend_failure(
    request: Request, model_id: str, backend_id: str, body: SimulateFailureBody
) -> dict:
    st = _state(request)
    if not st.settings.enable_simulate_failure:
        # Fault injection is off by default; answer as if the route does not exist.
        raise HTTPException(status_code=404, detail="Not Found")
    model = await st.registry.get_model(model_id)
    if model is None:
        raise ModelNotFoundError(f"model '{model_id}' not found")
    target = next((b for b in model.backends if b.id == backend_id), None)
    if target is None:
        raise ModelNotFoundError(f"backend '{backend_id}' not found on model '{model_id}'")

    key = f"{model_id}:{backend_id}"
    breaker = st.breakers.for_key(key)
    if body.failed:
        st.simulated_failures.add(key)
        target.health = HealthStatus.UNHEALTHY
        target.availability = Availability.UNAVAILABLE
        if body.trip_breaker:
            breaker.failures = max(breaker.failures, breaker.failure_threshold)
            breaker._open()
    else:
        st.simulated_failures.discard(key)
        breaker.state = CircuitState.CLOSED
        breaker.failures = 0
        breaker.opened_at = 0.0
        breaker._half_open_inflight = 0
        adapter = st.registry.adapter_for(model, target)
        try:
            health = await asyncio.wait_for(adapter.health(), timeout=5.0)
        except Exception:  # noqa: BLE001
            health = HealthStatus.UNHEALTHY
        target.health = health
        target.availability = (
            Availability.AVAILABLE if health == HealthStatus.HEALTHY else Availability.UNAVAILABLE
        )
    await st.registry.register(model)
    return {
        "key": key,
        "failed": body.failed,
        "health": target.health.value,
        "breaker": breaker.snapshot(),
    }


@router.get("/v1/router/status", dependencies=[Depends(require_auth)])
async def router_status(request: Request) -> dict:
    st = _state(request)
    decisions = await st.storage.list_decisions(limit=20) if st.storage else []
    return {
        "policy": st.router.policy.value if st.router else None,
        "breakers": st.breakers.snapshot() if st.breakers else {},
        "scheduler": st.scheduler.snapshot() if st.scheduler else {},
        "recent_decisions": decisions,
        "backend_stats": st.backend_stats,
        "latency_history": st.latency_history[-30:],
        "simulated_failures": sorted(st.simulated_failures),
    }


# --------------------------------------------------------------------------- #
# Chat completions
# --------------------------------------------------------------------------- #
@router.post("/v1/chat/completions", dependencies=[Depends(require_auth)], response_model=None)
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    x_request_id: str | None = Header(default=None, alias="X-Request-Id"),
    x_priority: int = Header(default=5, alias="X-Priority"),
    x_user: str | None = Header(default=None, alias="X-User"),
) -> JSONResponse | StreamingResponse:
    st = _state(request)
    request_id = x_request_id or getattr(request.state, "request_id", None) or "req-unknown"
    user = body.user or x_user or "anonymous"
    settings = st.settings

    candidates = await st.router.select(body, request_id=request_id)
    max_attempts = 1 + max(0, settings.max_retries)
    candidates = candidates[:max_attempts]

    if body.stream:
        return StreamingResponse(
            _stream(
                st, body, candidates, request_id=request_id, user=user, priority=x_priority, request=request
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-Id": request_id},
        )

    # ---- non-streaming with bounded retry / failover ----
    last_error: OrchestraError | None = None
    for idx, selected in enumerate(candidates):
        model = selected.model
        backend = selected.backend
        key = f"{model.model_id}:{backend.id}"
        adapter = st.registry.adapter_for(model, backend)
        model_name = model.backend_model_name(backend)
        breaker = st.breakers.for_key(key)
        t0 = time.monotonic()
        exec_start = t0
        backend_called = False
        M.IN_FLIGHT.labels(model.model_id, backend.id).inc()
        try:
            async with st.scheduler.acquire(
                request_id=request_id,
                user=user,
                backend_key=key,
                priority=x_priority,
                per_backend_limit=backend.concurrency_limit,
                queue_wait_timeout_s=settings.request_timeout_s,
            ) as permit:
                M.QUEUE_WAIT.labels(model.model_id, backend.id).observe(permit.wait_seconds)
                exec_start = time.monotonic()
                backend_called = True
                if st.is_node_failed(key):
                    raise BackendUnavailableError(
                        f"simulated node failure on '{backend.id}'", request_id=request_id
                    )
                try:
                    resp = await asyncio.wait_for(
                        adapter.generate(body, request_id=request_id, model_name=model_name),
                        timeout=settings.request_timeout_s,
                    )
                except TimeoutError as e:
                    raise TimeoutError_(
                        f"request timed out after {settings.request_timeout_s}s", request_id=request_id
                    ) from e
            now = time.monotonic()
            dur = now - t0
            exec_dur = now - exec_start
            resp.model = model.model_id
            breaker.on_success()
            _record_success(
                "chat.completions", model.model_id, backend.id, resp, dur, exec_dur, backend_health=backend.health
            )
            st.record_backend_result(
                key=key,
                backend_id=backend.id,
                backend_model=model_name,
                policy=st.router.policy.value,
                latency_ms=dur * 1000.0,
                prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
                completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
                failover=idx > 0,
            )
            return JSONResponse(
                status_code=200,
                content=json.loads(resp.model_dump_json()),
                headers={
                    "X-Queue-Wait-Ms": str(round(permit.wait_seconds * 1000, 3)),
                    "X-Request-Id": request_id,
                    "X-Orchestra-Backend": backend.id,
                    "X-Orchestra-Backend-Model": model_name,
                    "X-Orchestra-Policy": st.router.policy.value,
                    "X-Orchestra-Latency-Ms": str(round(dur * 1000.0, 1)),
                    "X-Orchestra-Failover": "true" if idx > 0 else "false",
                },
            )
        except asyncio.CancelledError:
            breaker.release_half_open()
            raise
        except OrchestraError as e:
            dur = time.monotonic() - t0
            if backend_called and _should_trip_breaker(e):
                breaker.on_failure()
            else:
                breaker.release_half_open()
            st.record_backend_result(
                key=key,
                backend_id=backend.id,
                backend_model=model_name,
                policy=st.router.policy.value,
                latency_ms=dur * 1000.0,
                error=True,
            )
            M.ERRORS_TOTAL.labels(model.model_id, backend.id, e.code).inc()
            M.REQUESTS_TOTAL.labels("chat.completions", model.model_id, backend.id, "error").inc()
            M.REQUEST_DURATION.labels("chat.completions", model.model_id, backend.id).observe(dur)
            last_error = e
            if not e.retryable or isinstance(e, (QueueFullError, PerUserLimitExceededError)):
                raise
        finally:
            M.IN_FLIGHT.labels(model.model_id, backend.id).dec()
    if last_error is not None:
        raise last_error
    raise NoBackendAvailableError("no backend produced a result", request_id=request_id)


def _record_success(
    route: str,
    model: str,
    backend: str,
    resp: ChatCompletionResponse,
    dur: float,
    exec_dur: float,
    *,
    backend_health: HealthStatus,
) -> None:
    M.REQUESTS_TOTAL.labels(route, model, backend, "success").inc()
    M.REQUEST_DURATION.labels(route, model, backend).observe(dur)
    if resp.usage:
        M.TOKENS_TOTAL.labels(model, backend, "prompt").inc(resp.usage.prompt_tokens)
        M.TOKENS_TOTAL.labels(model, backend, "completion").inc(resp.usage.completion_tokens)
        ct = resp.usage.completion_tokens
        if ct > 1:
            M.TPOT.labels(model, backend).observe(max(0.0, exec_dur / max(ct, 1)))


async def _stream(
    st: Any,
    body: ChatCompletionRequest,
    candidates: list[Any],
    *,
    request_id: str,
    user: str,
    priority: int,
    request: Request,
) -> AsyncIterator[str]:
    settings = st.settings
    sent_any = False
    last_error: OrchestraError | None = None

    for idx, selected in enumerate(candidates):
        model = selected.model
        backend = selected.backend
        key = f"{model.model_id}:{backend.id}"
        adapter = st.registry.adapter_for(model, backend)
        model_name = model.backend_model_name(backend)
        breaker = st.breakers.for_key(key)

        started = time.monotonic()
        first_token_at: float | None = None
        last_token_at: float | None = None
        n_tokens = 0
        usage_prompt_tokens: int | None = None
        usage_completion_tokens: int | None = None
        backend_called = False
        error: OrchestraError | None = None
        completed = False

        M.IN_FLIGHT.labels(model.model_id, backend.id).inc()
        try:
            async with st.scheduler.acquire(
                request_id=request_id,
                user=user,
                backend_key=key,
                priority=priority,
                per_backend_limit=backend.concurrency_limit,
                queue_wait_timeout_s=settings.request_timeout_s,
            ) as permit:
                M.QUEUE_WAIT.labels(model.model_id, backend.id).observe(permit.wait_seconds)
                backend_called = True
                if st.is_node_failed(key):
                    raise BackendUnavailableError(
                        f"simulated node failure on '{backend.id}'", request_id=request_id
                    )
                try:
                    async with asyncio.timeout(settings.request_timeout_s):
                        async for chunk in adapter.stream(body, request_id=request_id, model_name=model_name):
                            now = time.monotonic()
                            if first_token_at is None:
                                first_token_at = now
                                M.TTFT.labels(model.model_id, backend.id).observe(first_token_at - started)
                            if chunk.choices and chunk.choices[0].delta.content:
                                last_token_at = now
                                n_tokens += 1
                            if chunk.usage is not None:
                                if chunk.usage.prompt_tokens:
                                    usage_prompt_tokens = chunk.usage.prompt_tokens
                                if chunk.usage.completion_tokens:
                                    usage_completion_tokens = chunk.usage.completion_tokens
                            chunk.model = model.model_id
                            sent_any = True
                            yield _sse(chunk.model_dump_json())
                except TimeoutError as e:
                    raise TimeoutError_(
                        f"stream timed out after {settings.request_timeout_s}s", request_id=request_id
                    ) from e
            breaker.on_success()
            completed = True
        except asyncio.CancelledError:
            breaker.release_half_open()
            M.ERRORS_TOTAL.labels(model.model_id, backend.id, "cancelled").inc()
            raise
        except OrchestraError as e:
            error = e
            last_error = e
            if backend_called and _should_trip_breaker(e):
                breaker.on_failure()
            else:
                breaker.release_half_open()
            M.ERRORS_TOTAL.labels(model.model_id, backend.id, e.code).inc()
            can_failover = (
                not sent_any
                and e.retryable
                and (idx + 1) < len(candidates)
                and not isinstance(e, (QueueFullError, PerUserLimitExceededError))
            )
            if not can_failover:
                yield _sse(json.dumps({"error": e.to_dict()}))
                return
        finally:
            M.IN_FLIGHT.labels(model.model_id, backend.id).dec()
            dur = time.monotonic() - started
            M.REQUEST_DURATION.labels("chat.completions", model.model_id, backend.id).observe(dur)
            M.REQUESTS_TOTAL.labels(
                "chat.completions", model.model_id, backend.id, "error" if error else "success"
            ).inc()
            ct = usage_completion_tokens if usage_completion_tokens is not None else n_tokens
            if ct:
                M.TOKENS_TOTAL.labels(model.model_id, backend.id, "completion").inc(ct)
            if usage_prompt_tokens:
                M.TOKENS_TOTAL.labels(model.model_id, backend.id, "prompt").inc(usage_prompt_tokens)
            if first_token_at is not None and last_token_at is not None and ct > 1:
                tpot = max(0.0, (last_token_at - first_token_at) / max(ct - 1, 1))
                M.TPOT.labels(model.model_id, backend.id).observe(tpot)
            st.record_backend_result(
                key=key,
                backend_id=backend.id,
                backend_model=model_name,
                policy=st.router.policy.value,
                latency_ms=dur * 1000.0,
                prompt_tokens=usage_prompt_tokens or 0,
                completion_tokens=ct,
                failover=idx > 0,
                error=error is not None,
            )

        if completed:
            yield _sse("[DONE]")
            return

    if last_error is not None:
        yield _sse(json.dumps({"error": last_error.to_dict()}))
        return
    err = NoBackendAvailableError("no backend produced a stream", request_id=request_id)
    yield _sse(json.dumps({"error": err.to_dict()}))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
@router.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_metrics_access)])
async def metrics(request: Request) -> PlainTextResponse:
    st = _state(request)
    await _update_resource_gauges(st)
    body, content_type = M.render_metrics()
    return PlainTextResponse(content=body.decode("utf-8"), media_type=content_type)


async def _update_resource_gauges(st: Any) -> None:
    if st.scheduler:
        M.QUEUE_DEPTH.labels("default").set(st.scheduler.queue_depth())
    if st.resources:
        host = st.resources.host()
        if host.cpu_percent is not None:
            M.HOST_CPU_PERCENT.set(host.cpu_percent)
        if host.memory_total_bytes is not None:
            M.HOST_MEMORY_BYTES.labels("total").set(host.memory_total_bytes)
        if host.memory_used_bytes is not None:
            M.HOST_MEMORY_BYTES.labels("used").set(host.memory_used_bytes)
        if host.memory_available_bytes is not None:
            M.HOST_MEMORY_BYTES.labels("available").set(host.memory_available_bytes)
        for g in host.gpus:
            M.GPU_UTILIZATION.labels(str(g.index)).set(g.utilization_percent or 0.0)
            if g.memory_total_bytes is not None:
                M.GPU_MEMORY_BYTES.labels(str(g.index), "total").set(g.memory_total_bytes)
            if g.memory_used_bytes is not None:
                M.GPU_MEMORY_BYTES.labels(str(g.index), "used").set(g.memory_used_bytes)
        engine_map: dict[str, str] = {}
        if st.registry:
            try:
                for m in await st.registry.list_models():
                    for b in m.backends:
                        engine_map[f"{m.model_id}:{b.id}"] = b.engine.value
            except Exception:  # noqa: BLE001
                engine_map = {}
        try:
            backends = await st.resources.backends()
        except Exception:  # noqa: BLE001 - resource metrics must never break /metrics
            backends = {}
        for key, bm in backends.items():
            model, _, backend = key.partition(":")
            engine = engine_map.get(key) or bm.source or ""
            M.BACKEND_HEALTH.labels(model, backend, engine).set(M.health_value(bm.health.value))
            if bm.kv_cache_usage is not None:
                M.KV_CACHE_USAGE.labels(model, backend).set(bm.kv_cache_usage)
            if bm.prefix_cache_hit_rate is not None:
                M.PREFIX_CACHE_HIT_RATE.labels(model, backend).set(bm.prefix_cache_hit_rate)
            if bm.num_running is not None:
                M.BACKEND_NUM_RUNNING.labels(model, backend).set(bm.num_running)
            if bm.num_waiting is not None:
                M.BACKEND_NUM_WAITING.labels(model, backend).set(bm.num_waiting)
            if bm.generation_throughput_toks_per_s is not None:
                M.BACKEND_GEN_THROUGHPUT.labels(model, backend).set(bm.generation_throughput_toks_per_s)
    if st.breakers:
        for key, snap in st.breakers.snapshot().items():
            model, _, backend = key.partition(":")
            val = {"closed": 0.0, "open": 1.0, "half_open": 0.5}.get(snap["state"], 0.0)
            M.CIRCUIT_STATE.labels(model, backend).set(val)

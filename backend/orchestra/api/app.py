"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from orchestra.api.routes import router as api_router
from orchestra.config.settings import Settings, get_settings
from orchestra.core.errors import OrchestraError
from orchestra.core.ids import new_request_id
from orchestra.core.logging import configure_logging, get_logger
from orchestra.observability.tracing import setup_tracing
from orchestra.registry.models import Availability, HealthStatus
from orchestra.registry.registry import ModelRegistry
from orchestra.resources.monitor import ResourceMonitor
from orchestra.routing.circuit_breaker import CircuitBreakerRegistry
from orchestra.routing.router import Router, RoutingPolicy
from orchestra.scheduler.scheduler import Scheduler
from orchestra.storage import build_storage

log = get_logger("orchestra.api")


class AppState:
    def __init__(self) -> None:
        self.settings: Settings
        self.storage: Any = None
        self.registry: ModelRegistry | None = None
        self.scheduler: Scheduler | None = None
        self.router: Router | None = None
        self.breakers: CircuitBreakerRegistry | None = None
        self.resources: ResourceMonitor | None = None
        self.ready = False
        self.simulated_failures: set[str] = set()
        self.backend_stats: dict[str, dict[str, Any]] = {}
        self.latency_history: list[dict[str, Any]] = []

    def is_node_failed(self, key: str) -> bool:
        return key in self.simulated_failures

    def avg_latency_ms(self, key: str) -> float | None:
        st = self.backend_stats.get(key)
        return st.get("avg_latency_ms") if st else None

    def request_count(self, key: str) -> int:
        st = self.backend_stats.get(key)
        return int(st.get("requests", 0)) if st else 0

    def record_backend_result(
        self,
        *,
        key: str,
        backend_id: str,
        backend_model: str,
        policy: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        failover: bool = False,
        error: bool = False,
    ) -> None:
        entry = self.backend_stats.setdefault(
            key,
            {
                "backend_id": backend_id,
                "backend_model": backend_model,
                "requests": 0,
                "errors": 0,
                "avg_latency_ms": None,
                "last_latency_ms": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "last_used_ts": 0.0,
            },
        )
        entry["backend_model"] = backend_model
        entry["last_used_ts"] = time.time()
        if error:
            entry["errors"] += 1
            return
        entry["requests"] += 1
        entry["last_latency_ms"] = round(latency_ms, 1)
        prev_avg = entry["avg_latency_ms"]
        entry["avg_latency_ms"] = (
            round(latency_ms, 1) if prev_avg is None else round(0.6 * prev_avg + 0.4 * latency_ms, 1)
        )
        entry["prompt_tokens"] += max(0, int(prompt_tokens))
        entry["completion_tokens"] += max(0, int(completion_tokens))
        self.latency_history.append(
            {
                "ts": time.time(),
                "backend_id": backend_id,
                "backend_model": backend_model,
                "policy": policy,
                "latency_ms": round(latency_ms, 1),
                "prompt_tokens": max(0, int(prompt_tokens)),
                "completion_tokens": max(0, int(completion_tokens)),
                "failover": failover,
            }
        )
        if len(self.latency_history) > 50:
            self.latency_history = self.latency_history[-50:]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    if settings.allow_private_endpoints:
        os.environ["ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS"] = "1"
    configure_logging(settings.log_level, settings.json_logs)
    if not settings.auth_enabled() and settings.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning(
            "ORCHESTRA_API_KEYS is empty and host=%s: the gateway and control plane are unauthenticated",
            settings.host,
        )
    state = AppState()
    state.settings = settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # storage
        state.storage = build_storage(
            settings.storage_backend,
            sqlite_path=str(settings.sqlite_path),
            postgres_dsn=settings.postgres_dsn,
        )
        await state.storage.init()
        # registry
        state.registry = ModelRegistry(state.storage, timeout=settings.backend_read_timeout_s)
        loaded = await state.registry.load_yaml(settings.registry_yaml)
        log.info("registry loaded %d models from %s", loaded, settings.registry_yaml)
        # scheduler
        state.scheduler = Scheduler(
            max_queue_size=settings.max_queue_size,
            global_concurrency=settings.global_concurrency,
            per_user_concurrency=settings.per_user_concurrency,
            per_backend_concurrency=settings.per_backend_concurrency,
            request_timeout_s=settings.request_timeout_s,
        )
        # router
        state.breakers = CircuitBreakerRegistry(
            failure_threshold=settings.breaker_failure_threshold,
            recovery_timeout_s=settings.breaker_recovery_timeout_s,
        )
        state.router = Router(
            state.registry,
            state.breakers,
            policy=RoutingPolicy(settings.routing_policy)
            if _is_policy(settings.routing_policy)
            else RoutingPolicy.HEALTH_LOAD,
            inflight_fn=lambda key: state.scheduler.pending_for_backend(key) if state.scheduler else 0,
            latency_fn=state.avg_latency_ms,
            request_count_fn=state.request_count,
            default_model=settings.default_model,
        )
        state.resources = ResourceMonitor(state.registry)
        state.ready = True
        app.state.orchestra = state
        poller = None
        if settings.health_poll_interval_s > 0:
            poller = asyncio.create_task(_health_poller(state, settings.health_poll_interval_s))
        try:
            yield
        finally:
            if poller is not None:
                poller.cancel()
                try:
                    await poller
                except asyncio.CancelledError:
                    pass
            state.ready = False
            if state.registry:
                await state.registry.aclose()
            if state.storage:
                await state.storage.close()

    app = FastAPI(title="ORCHESTRA", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-Id") or new_request_id()
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        return response

    cors_origins = settings.cors_origin_list()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "X-Request-Id",
                "X-Queue-Wait-Ms",
                "X-Orchestra-Backend",
                "X-Orchestra-Backend-Model",
                "X-Orchestra-Policy",
                "X-Orchestra-Latency-Ms",
                "X-Orchestra-Failover",
            ],
        )

    @app.exception_handler(OrchestraError)
    async def orchestra_error_handler(request: Request, exc: OrchestraError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None) or exc.request_id
        return JSONResponse(
            status_code=exc.http_status,
            content={"error": {**exc.to_dict(), "request_id": request_id}},
            headers={"X-Request-Id": request_id or ""},
        )

    # asyncio.CancelledError inherits BaseException (not Exception); Starlette
    # propagates cancellation. We intentionally do NOT register an exception handler.

    app.include_router(api_router)
    setup_tracing(settings, app)
    app.state.orchestra = state
    return app


async def _health_poller(state: AppState, interval_s: float) -> None:
    """Periodically probe every backend and persist health/availability."""
    while True:
        try:
            await probe_all_backends(state)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("health poll failed")
        await asyncio.sleep(interval_s)


async def probe_all_backends(state: AppState) -> None:
    if not state.registry:
        return
    for model in await state.registry.list_models():
        changed = False
        for backend in model.backends:
            key = f"{model.model_id}:{backend.id}"
            if state.is_node_failed(key):
                health = HealthStatus.UNHEALTHY
            else:
                adapter = state.registry.adapter_for(model, backend)
                try:
                    health = await asyncio.wait_for(adapter.health(), timeout=5.0)
                except Exception:  # noqa: BLE001
                    health = HealthStatus.UNHEALTHY
            avail = {
                HealthStatus.HEALTHY: Availability.AVAILABLE,
                HealthStatus.DEGRADED: Availability.DEGRADED,
                HealthStatus.UNHEALTHY: Availability.UNAVAILABLE,
            }.get(health, Availability.UNKNOWN)
            if backend.health != health or backend.availability != avail:
                backend.health = health
                backend.availability = avail
                changed = True
        if changed:
            await state.registry.register(model)


def _is_policy(value: str) -> bool:
    try:
        RoutingPolicy(value)
        return True
    except ValueError:
        return False

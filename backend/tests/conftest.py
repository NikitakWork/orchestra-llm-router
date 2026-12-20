"""Pytest fixtures."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from orchestra.api.app import create_app
from orchestra.config.settings import Settings, reset_settings_cache
from orchestra.registry.models import (
    Availability,
    BackendInstance,
    Capability,
    Engine,
    HealthStatus,
    ModelInfo,
)
from orchestra.storage.memory import MemoryStorage


@pytest.fixture(autouse=True)
def _reset_settings():
    reset_settings_cache()
    yield
    reset_settings_cache()


def make_settings(**overrides) -> Settings:
    base = {
        "storage_backend": "memory",
        "registry_yaml": "config/models.yaml",
        "api_keys": "",
        "request_timeout_s": 5.0,
        "max_queue_size": 10,
        "global_concurrency": 4,
        "per_user_concurrency": 4,
        "per_backend_concurrency": 4,
        "max_retries": 1,
        "health_poll_interval_s": 0.0,
        "enable_simulate_failure": True,
        "metrics_public": True,
    }
    base.update(overrides)
    return Settings(**base)


def make_model(
    model_id="m", *, backends=None, capabilities=None, max_context_tokens=8192, engine=Engine.MOCK
):
    return ModelInfo(
        model_id=model_id,
        version="1.0.0",
        engine=engine,
        capabilities=capabilities or {Capability.STREAMING},
        max_context_tokens=max_context_tokens,
        availability=Availability.AVAILABLE,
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


@pytest.fixture
def memory_storage() -> MemoryStorage:
    return MemoryStorage()


@pytest.fixture
def test_client() -> Generator[TestClient, None, None]:
    """FastAPI TestClient with lifespan (registry + scheduler initialised)."""
    settings = make_settings()
    app = create_app(settings)
    with TestClient(app) as client:
        yield client

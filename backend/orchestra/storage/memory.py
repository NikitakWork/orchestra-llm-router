"""In-memory storage (non-persistent). For tests and `storage_backend=memory`."""

from __future__ import annotations

from typing import Any

from orchestra.registry.models import ModelInfo
from orchestra.storage.base import Storage


class MemoryStorage(Storage):
    def __init__(self) -> None:
        self._models: dict[str, ModelInfo] = {}
        self._decisions: list[dict[str, Any]] = []

    async def init(self) -> None:
        return None

    async def upsert_model(self, model: ModelInfo) -> None:
        self._models[model.model_id] = model

    async def get_model(self, model_id: str) -> ModelInfo | None:
        return self._models.get(model_id)

    async def list_models(self) -> list[ModelInfo]:
        return list(self._models.values())

    async def delete_model(self, model_id: str) -> bool:
        return self._models.pop(model_id, None) is not None

    async def record_decision(self, decision: dict[str, Any]) -> None:
        self._decisions.append(decision)

    async def list_decisions(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._decisions[-limit:]

    async def close(self) -> None:
        return None

"""Storage interface for persistent registry + decision logging."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from orchestra.registry.models import ModelInfo


class Storage(ABC):
    @abstractmethod
    async def init(self) -> None: ...

    @abstractmethod
    async def upsert_model(self, model: ModelInfo) -> None: ...

    @abstractmethod
    async def get_model(self, model_id: str) -> ModelInfo | None: ...

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    async def delete_model(self, model_id: str) -> bool: ...

    @abstractmethod
    async def record_decision(self, decision: dict[str, Any]) -> None: ...

    @abstractmethod
    async def list_decisions(self, limit: int = 100) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def close(self) -> None: ...

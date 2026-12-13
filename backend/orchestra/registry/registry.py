"""Model registry: YAML configuration + persistent storage + adapter factory."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import yaml

from orchestra.adapters import build_adapter
from orchestra.adapters.base import InferenceAdapter
from orchestra.registry.models import BackendInstance, ModelInfo, ModelRegistryFile
from orchestra.storage.base import Storage

_API_KEY_ENV_PREFIX = "ORCHESTRA_BACKEND_"


class ModelRegistry:
    def __init__(self, storage: Storage, *, timeout: float = 120.0) -> None:
        self.storage = storage
        self.timeout = timeout
        self._adapters: dict[str, InferenceAdapter] = {}

    # ------------------------- loading ------------------------- #
    async def load_yaml(self, path: str | Path) -> int:
        """Load models from a YAML file. Returns number of models loaded."""

        path = Path(path)
        if not path.exists():
            return 0
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        raw = yaml.safe_load(text) or {}
        parsed = ModelRegistryFile.model_validate(raw)
        for model in parsed.models:
            await self.register(model)
        return len(parsed.models)

    async def load_persisted(self) -> int:
        models = await self.storage.list_models()
        for m in models:
            await self.storage.upsert_model(m)  # no-op normalize
        return len(models)

    # ------------------------- CRUD ------------------------- #
    async def register(self, model: ModelInfo) -> ModelInfo:
        await self.storage.upsert_model(model)
        return model

    async def get_model(self, model_id: str) -> ModelInfo | None:
        return await self.storage.get_model(model_id)

    async def list_models(self) -> list[ModelInfo]:
        return await self.storage.list_models()

    async def remove(self, model_id: str) -> bool:
        # close cached adapters for this model's backends
        for key in [k for k in self._adapters if k.startswith(f"{model_id}:")]:
            adapter = self._adapters.pop(key)
            await adapter.aclose()
        return await self.storage.delete_model(model_id)

    # ------------------------- adapters ------------------------- #
    def _api_key_for(self, backend: BackendInstance) -> str | None:
        if backend.api_key_env:
            return os.environ.get(backend.api_key_env) or os.environ.get(_API_KEY_ENV_PREFIX + backend.api_key_env)
        return None

    def adapter_for(self, model: ModelInfo, backend: BackendInstance) -> InferenceAdapter:
        key = f"{model.model_id}:{backend.id}"
        adapter = self._adapters.get(key)
        if adapter is None:
            adapter = build_adapter(
                backend.engine,
                endpoint=backend.endpoint,
                backend_id=backend.id,
                api_key=self._api_key_for(backend),
                backend_model=model.backend_model_name(backend),
                timeout=self.timeout,
            )
            self._adapters[key] = adapter
        return adapter

    async def aclose(self) -> None:
        for adapter in self._adapters.values():
            await adapter.aclose()
        self._adapters.clear()

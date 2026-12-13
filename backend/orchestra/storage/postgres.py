"""Optional PostgreSQL storage. Requires the `postgres` extra (`asyncpg`).

Falls back is NOT automatic; `storage_backend=postgres` requires `postgres_dsn`.
"""

from __future__ import annotations

import json
from typing import Any

from orchestra.registry.models import ModelInfo
from orchestra.storage.base import Storage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    data JSONB NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS routing_decisions (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT,
    model_id TEXT,
    backend_id TEXT,
    policy TEXT,
    ts DOUBLE PRECISION NOT NULL,
    data JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_ts ON routing_decisions(ts);
"""


class PostgresStorage(Storage):
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._pool: Any = None

    async def init(self) -> None:
        try:
            import asyncpg  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("asyncpg not installed; install orchestra[postgres]") from e
        self._pool = await asyncpg.create_pool(self.dsn)
        async with self._pool.acquire() as conn:
            await conn.execute(_SCHEMA)

    async def upsert_model(self, model: ModelInfo) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO models(model_id,data,updated_at) VALUES($1,$2,$3) "
                "ON CONFLICT(model_id) DO UPDATE SET data=EXCLUDED.data, updated_at=EXCLUDED.updated_at",
                model.model_id,
                model.model_dump_json(),
                model.updated_at,
            )

    async def get_model(self, model_id: str) -> ModelInfo | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT data FROM models WHERE model_id=$1", model_id)
            if not row:
                return None
            return _decode_model(row["data"])

    async def list_models(self) -> list[ModelInfo]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT data FROM models ORDER BY model_id")
            return [_decode_model(r["data"]) for r in rows]

    async def delete_model(self, model_id: str) -> bool:
        async with self._pool.acquire() as conn:
            res = await conn.execute("DELETE FROM models WHERE model_id=$1", model_id)
            return bool(res.endswith("1"))

    async def record_decision(self, decision: dict[str, Any]) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO routing_decisions(request_id,model_id,backend_id,policy,ts,data) "
                "VALUES($1,$2,$3,$4,$5,$6)",
                decision.get("request_id"),
                decision.get("model_id"),
                decision.get("backend_id"),
                decision.get("policy"),
                decision.get("ts"),
                json.dumps(decision),
            )

    async def list_decisions(self, limit: int = 100) -> list[dict[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT data FROM routing_decisions ORDER BY id DESC LIMIT $1", limit)
            return [_decode_json(r["data"]) for r in rows]

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()


def _decode_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    return dict(json.loads(raw))


def _decode_model(raw: Any) -> ModelInfo:
    if isinstance(raw, dict):
        return ModelInfo.model_validate(raw)
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    return ModelInfo.model_validate_json(raw)

"""SQLite persistent storage (stdlib ``sqlite3``, sync calls offloaded to threads)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

from orchestra.registry.models import ModelInfo
from orchestra.storage.base import Storage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS routing_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    model_id TEXT,
    backend_id TEXT,
    policy TEXT,
    ts REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_ts ON routing_decisions(ts);
"""


class SQLiteStorage(Storage):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
        return self._conn

    async def init(self) -> None:
        def _() -> None:
            self._connect().executescript(_SCHEMA)
            self._connect().commit()

        await asyncio.to_thread(_)

    async def upsert_model(self, model: ModelInfo) -> None:
        data = model.model_dump_json()
        updated_at = model.updated_at

        def _() -> None:
            conn = self._connect()
            conn.execute(
                "INSERT INTO models(model_id,data,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(model_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
                (model.model_id, data, updated_at),
            )
            conn.commit()

        await asyncio.to_thread(_)

    async def get_model(self, model_id: str) -> ModelInfo | None:
        def _() -> ModelInfo | None:
            row = self._connect().execute("SELECT data FROM models WHERE model_id=?", (model_id,)).fetchone()
            return ModelInfo.model_validate_json(row["data"]) if row else None

        return await asyncio.to_thread(_)

    async def list_models(self) -> list[ModelInfo]:
        def _() -> list[ModelInfo]:
            rows = self._connect().execute("SELECT data FROM models ORDER BY model_id").fetchall()
            return [ModelInfo.model_validate_json(r["data"]) for r in rows]

        return await asyncio.to_thread(_)

    async def delete_model(self, model_id: str) -> bool:
        def _() -> bool:
            conn = self._connect()
            cur = conn.execute("DELETE FROM models WHERE model_id=?", (model_id,))
            conn.commit()
            return cur.rowcount > 0

        return await asyncio.to_thread(_)

    async def record_decision(self, decision: dict[str, Any]) -> None:
        def _() -> None:
            conn = self._connect()
            conn.execute(
                "INSERT INTO routing_decisions(request_id,model_id,backend_id,policy,ts,data) VALUES(?,?,?,?,?,?)",
                (
                    decision.get("request_id"),
                    decision.get("model_id"),
                    decision.get("backend_id"),
                    decision.get("policy"),
                    decision.get("ts"),
                    json.dumps(decision, ensure_ascii=False),
                ),
            )
            conn.commit()

        await asyncio.to_thread(_)

    async def list_decisions(self, limit: int = 100) -> list[dict[str, Any]]:
        def _() -> list[dict[str, Any]]:
            rows = self._connect().execute(
                "SELECT data FROM routing_decisions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [json.loads(r["data"]) for r in rows]

        return await asyncio.to_thread(_)

    async def close(self) -> None:
        def _() -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

        await asyncio.to_thread(_)

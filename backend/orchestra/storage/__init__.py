"""Persistent storage."""

from __future__ import annotations

from orchestra.storage.base import Storage
from orchestra.storage.memory import MemoryStorage
from orchestra.storage.sqlite import SQLiteStorage

__all__ = ["MemoryStorage", "PostgresStorage", "SQLiteStorage", "Storage", "build_storage"]


def build_storage(backend: str, *, sqlite_path: str, postgres_dsn: str | None) -> Storage:
    backend = backend.lower()
    if backend == "memory":
        return MemoryStorage()
    if backend == "sqlite":
        return SQLiteStorage(sqlite_path)
    if backend == "postgres":
        if not postgres_dsn:
            raise ValueError("postgres storage requires ORCHESTRA_POSTGRES_DSN")
        from orchestra.storage.postgres import PostgresStorage

        return PostgresStorage(postgres_dsn)
    raise ValueError(f"unknown storage backend: {backend}")

"""ASGI entry point. Run: uvicorn orchestra.main:app  (or `python -m orchestra.main`)."""

from __future__ import annotations

import os

# Default to local real Ollama backends + in-memory storage (no external DB/Prometheus required).
os.environ.setdefault("ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS", "1")
os.environ.setdefault("ORCHESTRA_REGISTRY_YAML", "config/models.local.yaml")
os.environ.setdefault("ORCHESTRA_STORAGE_BACKEND", "memory")
os.environ.setdefault("ORCHESTRA_DEFAULT_MODEL", "orchestra-local")

from orchestra.api.app import create_app

app = create_app()

if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    from orchestra.config.settings import get_settings

    s = get_settings()
    uvicorn.run("orchestra.main:app", host=s.host, port=s.port, log_level=s.log_level.lower())

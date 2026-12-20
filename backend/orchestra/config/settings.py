"""Application configuration via pydantic-settings.

Secrets are read from environment variables only. No API keys are stored in source.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ORCHESTRA_", env_file=".env", extra="ignore")

    # --- runtime ---
    env: str = "local"
    log_level: str = "INFO"
    json_logs: bool = True
    host: str = "127.0.0.1"
    port: int = 8001
    # Allow loopback/private-network backend endpoints (local Ollama, LAN vLLM).
    # Cloud metadata hosts stay blocked regardless.
    allow_private_endpoints: bool = False
    # Background backend health probing; 0 disables.
    health_poll_interval_s: float = 10.0
    cors_origins: str = (
        "http://localhost:5175,http://127.0.0.1:5175,"
        "tauri://localhost,http://tauri.localhost,https://tauri.localhost"
    )

    # --- paths ---
    registry_yaml: Path = Path("config/models.yaml")
    storage_backend: str = "sqlite"  # sqlite | postgres | memory
    sqlite_path: Path = Path("data/orchestra.db")
    postgres_dsn: str | None = None  # e.g. postgresql://user:pass@host/db ; passed via env

    # --- auth ---
    # If empty, auth is disabled (documented). Comma-separated list of allowed keys.
    api_keys: str = ""  # ORCHESTRA_API_KEYS="k1,k2"
    auth_header: str = "Authorization"
    # Safe-by-default exposure of operational endpoints.
    # simulate-failure is a fault-injection control: disabled unless explicitly enabled.
    enable_simulate_failure: bool = False
    # /metrics: with API keys configured it needs a key. Without keys it is served to
    # loopback clients only, unless metrics_public is set (e.g. Prometheus on another host).
    metrics_public: bool = False

    # --- scheduler ---
    request_timeout_s: float = 120.0
    max_queue_size: int = 1000
    global_concurrency: int = 64
    per_user_concurrency: int = 8
    per_backend_concurrency: int = 32
    max_retries: int = 1  # bounded retries against alternate backends

    # --- circuit breaker ---
    breaker_failure_threshold: int = 5
    breaker_recovery_timeout_s: float = 30.0

    # --- backend http ---
    backend_connect_timeout_s: float = 5.0
    backend_read_timeout_s: float = 120.0
    backend_max_connections: int = 100

    # --- routing ---
    routing_policy: str = "health_load"  # capability|load|latency|cost|health|health_load
    default_model: str = ""

    # --- observability ---
    otel_enabled: bool = False
    otel_endpoint: str | None = None
    service_name: str = "orchestra"

    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    def auth_enabled(self) -> bool:
        return bool(self.api_key_set())

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()

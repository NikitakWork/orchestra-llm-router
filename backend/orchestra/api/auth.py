"""API-key authentication. Keys come from env only, never source. Auth disabled if none configured."""

from __future__ import annotations

from fastapi import Header, Request

from orchestra.config.settings import get_settings
from orchestra.core.errors import AuthenticationError


async def require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    orchestra_state = getattr(request.app.state, "orchestra", None)
    settings = getattr(orchestra_state, "settings", None) or get_settings()
    if not settings.auth_enabled():
        return
    keys = settings.api_key_set()
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if token is None or token not in keys:
        raise AuthenticationError("invalid or missing API key")


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


async def require_metrics_access(request: Request) -> None:
    """Guard for /metrics: API key when configured, otherwise loopback-only unless metrics_public."""
    orchestra_state = getattr(request.app.state, "orchestra", None)
    settings = getattr(orchestra_state, "settings", None) or get_settings()
    if settings.auth_enabled():
        await require_auth(
            request,
            authorization=request.headers.get("authorization"),
            x_api_key=request.headers.get("x-api-key"),
        )
        return
    if settings.metrics_public:
        return
    client = request.client.host if request.client else ""
    if client not in _LOOPBACK:
        raise AuthenticationError("/metrics is restricted to loopback; set ORCHESTRA_API_KEYS or ORCHESTRA_METRICS_PUBLIC=true")

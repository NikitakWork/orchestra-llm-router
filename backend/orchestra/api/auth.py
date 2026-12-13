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

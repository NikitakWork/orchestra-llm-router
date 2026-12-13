"""Identifier helpers."""

from __future__ import annotations

import uuid


def new_request_id() -> str:
    return f"req-{uuid.uuid4().hex}"


def new_chat_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"

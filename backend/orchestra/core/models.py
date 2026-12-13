"""OpenAI-compatible request/response models (Pydantic v2).

We accept a permissive superset of the OpenAI chat schema and forward unknown
fields to backends where safe. We never silently drop required OpenAI fields.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request.

    ``model`` is required. ``messages`` is required and non-empty. Unknown fields
    are preserved (``extra="allow"``) and forwarded to backends.
    """

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    n: int | None = Field(default=None, ge=1, le=8)
    seed: int | None = None
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    logit_bias: dict[str, float] | None = None

    @field_validator("messages")
    @classmethod
    def _non_empty_messages(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if not v:
            raise ValueError("messages must not be empty")
        return v

    def effective_max_tokens(self) -> int | None:
        return self.max_tokens or self.max_completion_tokens

    def estimated_prompt_chars(self) -> int:
        total = 0
        for m in self.messages:
            c = m.content
            if isinstance(c, str):
                total += len(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        total += len(str(part.get("text", "")))
            for extra in (m.name or "", m.tool_call_id or ""):
                total += len(extra)
        return total

    def user_key(self) -> str:
        return self.user or "anonymous"

    def to_backend_payload(self, *, model_override: str | None = None, stream: bool | None = None) -> dict[str, Any]:
        """Serialize to an OpenAI-compatible payload for the backend.

        ``model_override`` lets the adapter rewrite the model name to the backend's
        own naming. ORCHESTRA-internal fields are stripped.
        """

        payload = self.model_dump(exclude_none=True)
        if model_override is not None:
            payload["model"] = model_override
        if stream is not None:
            payload["stream"] = stream
        # Remove ORCHESTRA-only hints if a caller injected them.
        for k in list(payload.keys()):
            if k.startswith("x_orchestra_"):
                payload.pop(k, None)
        return payload


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None
    logprobs: Any | None = None


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage | None = None


class Delta(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str | None = None
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChunkChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    delta: Delta = Field(default_factory=Delta)
    finish_reason: str | None = None
    logprobs: Any | None = None


class ChatCompletionChunk(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChunkChoice] = Field(default_factory=list)
    usage: Usage | None = None

"""Shared implementation for OpenAI-compatible engines (vLLM, SGLang, Ollama).

Both vLLM and SGLang expose ``POST /v1/chat/completions`` with OpenAI semantics
and SSE streaming terminated by ``data: [DONE]``. Engine-specific differences
(health, discovery, metrics endpoints, metric names) live in subclasses.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from orchestra.adapters.base import InferenceAdapter
from orchestra.core.errors import AdapterError, BackendTimeoutError, BackendUnavailableError
from orchestra.core.models import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

_DONE = "[DONE]"


class OpenAICompatAdapter(InferenceAdapter):
    """Base adapter for OpenAI-compatible backends."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = httpx.AsyncClient(
            base_url=self.endpoint,
            timeout=httpx.Timeout(self.timeout, connect=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @property
    def chat_url(self) -> str:
        return "/v1/chat/completions"

    # ------------------------- non-streaming ------------------------- #
    async def generate(
        self, request: ChatCompletionRequest, *, request_id: str, model_name: str | None = None
    ) -> ChatCompletionResponse:
        payload = request.to_backend_payload(model_override=model_name or self.backend_model, stream=False)
        try:
            resp = await self._client.post(self.chat_url, json=payload, headers=self._headers())
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"{self.engine.value} backend timed out", request_id=request_id) from e
        except httpx.HTTPError as e:
            raise BackendUnavailableError(
                f"{self.engine.value} backend unreachable: {e}", request_id=request_id
            ) from e
        _raise_for_status(resp, request_id, self.engine.value)
        try:
            data = resp.json()
        except json.JSONDecodeError as e:
            raise AdapterError(f"{self.engine.value} returned invalid JSON", request_id=request_id) from e
        try:
            return ChatCompletionResponse.model_validate(data)
        except ValueError as e:
            raise AdapterError(
                f"{self.engine.value} returned unexpected schema: {e}", request_id=request_id
            ) from e

    # --------------------------- streaming --------------------------- #
    async def stream(
        self, request: ChatCompletionRequest, *, request_id: str, model_name: str | None = None
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = request.to_backend_payload(model_override=model_name or self.backend_model, stream=True)
        # Ask engines to emit a final usage chunk when supported.
        payload.setdefault("stream_options", {"include_usage": True})
        try:
            async with self._client.stream(
                "POST", self.chat_url, json=payload, headers=self._headers()
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise AdapterError(
                        f"{self.engine.value} streaming error {resp.status_code}: {body[:500]}",
                        request_id=request_id,
                        http_status=resp.status_code if resp.status_code >= 500 else 502,
                        retryable=resp.status_code >= 500 or resp.status_code == 429,
                        details={"status_code": resp.status_code},
                    )
                async for line in resp.aiter_lines():
                    chunk = _parse_sse_line(line, request_id, self.engine.value)
                    if chunk is _DONE_SENTINEL:
                        break
                    if isinstance(chunk, ChatCompletionChunk):
                        yield chunk
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(
                f"{self.engine.value} streaming timed out", request_id=request_id
            ) from e
        except httpx.HTTPError as e:
            # Cancellation propagates; transport errors during streaming are normalized.
            raise BackendUnavailableError(
                f"{self.engine.value} streaming failed: {e}", request_id=request_id
            ) from e

    async def aclose(self) -> None:
        await self._client.aclose()


_DONE_SENTINEL = object()


def _parse_sse_line(line: str, request_id: str, engine: str) -> ChatCompletionChunk | object | None:
    if not line or not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if not data:
        return None
    if data == _DONE:
        return _DONE_SENTINEL
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None
    try:
        return ChatCompletionChunk.model_validate(obj)
    except ValueError as e:
        raise AdapterError(f"{engine} returned unexpected chunk schema: {e}", request_id=request_id) from e


def _raise_for_status(resp: httpx.Response, request_id: str, engine: str) -> None:
    if resp.status_code < 400:
        return
    body = resp.text[:500]
    retryable = resp.status_code >= 500 or resp.status_code == 429
    if resp.status_code == 503:
        raise BackendUnavailableError(
            f"{engine} returned 503: {body[:200]}",
            request_id=request_id,
            retryable=retryable,
            details={"status_code": resp.status_code},
        )
    raise AdapterError(
        f"{engine} returned {resp.status_code}: {body}",
        request_id=request_id,
        http_status=resp.status_code if resp.status_code >= 500 else 502,
        retryable=retryable,
        details={"status_code": resp.status_code},
    )


async def fetch_prometheus(client: httpx.AsyncClient, path: str, headers: dict[str, str]) -> str:
    try:
        resp = await client.get(path, headers=headers)
        resp.raise_for_status()
        return resp.text
    except httpx.HTTPError as e:
        raise BackendUnavailableError(f"metrics endpoint failed: {e}") from e

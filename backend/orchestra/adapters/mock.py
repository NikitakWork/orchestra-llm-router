"""Mock adapter. Deterministic, no network, no GPU.

Used for tests, demos and validating the gateway before real engines exist. Kept
entirely separate from real backend implementations. Streaming yields one token
at a time. Metrics are real observed values for the mock itself (request counts),
never fabricated production telemetry.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from orchestra.adapters.base import BackendMetrics, InferenceAdapter
from orchestra.core.ids import new_chat_completion_id
from orchestra.core.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    Usage,
)
from orchestra.registry.models import Capability, Engine, HealthStatus, Modality, ModelInfo, Quantization


class MockAdapter(InferenceAdapter):
    engine = Engine.MOCK

    def __init__(self, *, endpoint: str = "mock://local", backend_id: str = "mock-1",
                 backend_model: str | None = None, model_id: str = "mock-model",
                 response_text: str | None = None, token_delay_s: float = 0.0,
                 fail: bool = False, timeout: float = 120.0, api_key: str | None = None) -> None:
        super().__init__(endpoint=endpoint, backend_id=backend_id, api_key=api_key,
                         backend_model=backend_model, timeout=timeout)
        self.model_id = model_id
        self.response_text = response_text or "MOCK_RESPONSE"
        self.token_delay_s = token_delay_s
        self.fail = fail
        self.requests_total = 0
        self.generation_tokens_total = 0
        self.prompt_tokens_total = 0

    async def health(self) -> HealthStatus:
        return HealthStatus.UNHEALTHY if self.fail else HealthStatus.HEALTHY

    async def discover_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                model_id=self.backend_model or self.model_id,
                version="mock-1.0",
                engine=Engine.MOCK,
                capabilities={Capability.STREAMING, Capability.TOOL_CALLING, Capability.JSON_MODE},
                modalities={Modality.TEXT},
                max_context_tokens=8192,
                quantization=Quantization.NONE,
                backends=[],
            )
        ]

    def _prompt_tokens(self, request: ChatCompletionRequest) -> int:
        # crude deterministic estimate: ~4 chars/token; NOT a real tokenizer count
        return max(1, request.estimated_prompt_chars() // 4)

    async def generate(self, request: ChatCompletionRequest, *, request_id: str,
                       model_name: str | None = None) -> ChatCompletionResponse:
        if self.fail:
            from orchestra.core.errors import BackendUnavailableError

            raise BackendUnavailableError("mock backend configured to fail", request_id=request_id)
        if self.token_delay_s:
            await asyncio.sleep(self.token_delay_s)
        self.requests_total += 1
        prompt_tokens = self._prompt_tokens(request)
        completion_tokens = max(1, len(self.response_text) // 4)
        self.prompt_tokens_total += prompt_tokens
        self.generation_tokens_total += completion_tokens
        return ChatCompletionResponse(
            id=new_chat_completion_id(),
            created=int(time.time()),
            model=model_name or self.backend_model or self.model_id,
            choices=[Choice(index=0, message=ChatMessage(role="assistant", content=self.response_text), finish_reason="stop")],
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=prompt_tokens + completion_tokens),
        )

    async def stream(self, request: ChatCompletionRequest, *, request_id: str,
                     model_name: str | None = None) -> AsyncIterator[ChatCompletionChunk]:
        if self.fail:
            from orchestra.core.errors import BackendUnavailableError

            raise BackendUnavailableError("mock backend configured to fail", request_id=request_id)
        self.requests_total += 1
        cid = new_chat_completion_id()
        created = int(time.time())
        model = model_name or self.backend_model or self.model_id
        prompt_tokens = self._prompt_tokens(request)
        self.prompt_tokens_total += prompt_tokens
        # role chunk first (OpenAI semantics)
        yield ChatCompletionChunk(id=cid, created=created, model=model,
                                  choices=[ChunkChoice(index=0, delta=Delta(role="assistant", content=""), finish_reason=None)])
        tokens = self.response_text.split(" ") if self.response_text else [""]
        produced = ""
        for i, tok in enumerate(tokens):
            piece = tok + (" " if i < len(tokens) - 1 else "")
            produced += piece
            if self.token_delay_s:
                await asyncio.sleep(self.token_delay_s)
            yield ChatCompletionChunk(id=cid, created=created, model=model,
                                      choices=[ChunkChoice(index=0, delta=Delta(content=piece), finish_reason=None)])
        completion_tokens = max(1, len(produced) // 4)
        self.generation_tokens_total += completion_tokens
        # finish chunk
        yield ChatCompletionChunk(id=cid, created=created, model=model,
                                  choices=[ChunkChoice(index=0, delta=Delta(), finish_reason="stop")])
        # usage chunk (OpenAI include_usage semantics)
        yield ChatCompletionChunk(
            id=cid, created=created, model=model, choices=[],
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=prompt_tokens + completion_tokens),
        )

    async def metrics(self) -> BackendMetrics:
        return BackendMetrics(
            health=await self.health(),
            num_running=0,
            num_waiting=0,
            kv_cache_usage=None,
            prefix_cache_hit_rate=None,
            raw={
                "requests_total": self.requests_total,
                "prompt_tokens_total": self.prompt_tokens_total,
                "generation_tokens_total": self.generation_tokens_total,
            },
            source="mock",
        )

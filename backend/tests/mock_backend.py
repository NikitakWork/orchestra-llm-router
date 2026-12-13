"""Protocol-compatible mock inference engine (vLLM/SGLang style) for testing adapters.

NOT a real inference engine. Implements the official OpenAI-compatible surface
plus health + Prometheus metrics so adapters can be validated without GPU.
"""

from __future__ import annotations

import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def build_mock_engine_app(engine: str = "vllm", *, fail: bool = False, metrics_text: str | None = None) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        if fail:
            return JSONResponse(status_code=503, content={"error": "failing"})
        return JSONResponse(status_code=200, content={})

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": int(time.time()), "owned_by": engine, "max_model_len": 32768}]}

    @app.get("/get_model_info")
    async def model_info():
        return {"model_path": MODEL_ID, "max_total_num_tokens": 32768}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        if fail:
            return JSONResponse(status_code=503, content={"error": {"message": "backend failure"}})
        body = await req.json()
        model = body.get("model", MODEL_ID)
        stream = bool(body.get("stream"))
        if not stream:
            return {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello from mock"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }

        async def gen():
            for piece in ["hello", " from", " mock"]:
                chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(done)}\n\n"
            usage = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                     "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
            yield f"data: {json.dumps(usage)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/metrics")
    async def metrics():
        if metrics_text is not None:
            return PlainTextResponse(metrics_text)
        if engine == "sglang":
            body = (
                "# HELP sglang:num_running_reqs running\nsglang:num_running_reqs 2\n"
                "sglang:num_queue_reqs 1\nsglang:token_usage 0.42\nsglang:cache_hit_rate 0.31\n"
                "sglang:gen_throughput 123.4\nsglang:prompt_tokens_total 100\nsglang:generation_tokens_total 50\n"
            )
        else:
            body = (
                "# HELP vllm:num_requests_running running\nvllm:num_requests_running 3\n"
                "vllm:num_requests_waiting 2\nvllm:gpu_cache_usage_perc 0.55\nvllm:gpu_prefix_cache_hit_rate 0.27\n"
                "vllm:avg_generation_throughput_toks_per_s 88.8\nvllm:prompt_tokens_total 200\nvllm:generation_tokens_total 80\n"
            )
        return PlainTextResponse(body)

    return app

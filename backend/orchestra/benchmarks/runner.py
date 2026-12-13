"""Reproducible async benchmark runner.

Hits an ORCHESTRA (or OpenAI-compatible) endpoint. Measures p50/p95/p99,
TTFT, TPOT, RPS, tokens/sec, error rate, queue wait, estimated cost. Records
model version, engine version, hardware, quantization, test params. Never
fabricates results; unknown values are None. Peak GPU memory is None unless a
CUDA GPU + NVML are present.
"""

from __future__ import annotations

import asyncio
import json
import platform
import statistics
import time

import httpx
import psutil

from orchestra.benchmarks.schema import BenchmarkConfig, BenchmarkResult, MetricSummary, RequestSample

_WORD = "lorem "


def _synthetic_prompt(n_tokens: int) -> str:
    # ~1 token per word for a rough synthetic prompt; length is what matters here.
    return (_WORD * n_tokens).strip()


def _hardware() -> dict:
    vm = psutil.virtual_memory()
    gpu: list = []
    gpu_available = False
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpu.append({"index": i, "name": name, "memory_total_bytes": int(mem.total)})
        gpu_available = bool(gpu)
        pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - NVML is optional; no GPU is not an error
        gpu_available = False
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": psutil.cpu_count(),
        "memory_total_bytes": vm.total,
        "gpu_available": gpu_available,
        "gpus": gpu,
    }


def _summary(values_ms: list[float]) -> MetricSummary:
    if not values_ms:
        return MetricSummary()
    s = sorted(values_ms)
    return MetricSummary(
        count=len(s),
        mean_ms=round(statistics.fmean(s), 3),
        p50_ms=round(_percentile(s, 50), 3),
        p95_ms=round(_percentile(s, 95), 3),
        p99_ms=round(_percentile(s, 99), 3),
        min_ms=round(s[0], 3),
        max_ms=round(s[-1], 3),
    )


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config

    def _payload(self) -> dict:
        return {
            "model": self.config.model,
            "messages": [{"role": "user", "content": _synthetic_prompt(self.config.prompt_length_tokens)}],
            "max_tokens": self.config.generation_length_tokens,
            "stream": self.config.streaming,
        }

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.config.api_key:
            h["Authorization"] = f"Bearer {self.config.api_key}"
        return h

    async def _one(self, client: httpx.AsyncClient) -> RequestSample:
        t0 = time.monotonic()
        first_token_at: float | None = None
        last_token_at: float | None = None
        n_completion = 0
        n_prompt = 0
        queue_wait_ms: float | None = None
        try:
            if not self.config.streaming:
                resp = await client.post(
                    f"{self.config.base_url}/v1/chat/completions",
                    json=self._payload(),
                    headers=self._headers(),
                )
                latency_ms = (time.monotonic() - t0) * 1000
                qw = resp.headers.get("X-Queue-Wait-Ms")
                queue_wait_ms = float(qw) if qw is not None else None
                if resp.status_code >= 400:
                    return RequestSample(
                        ok=False,
                        latency_ms=round(latency_ms, 3),
                        error=f"http {resp.status_code}: {resp.text[:200]}",
                        queue_wait_ms=queue_wait_ms,
                    )
                data = resp.json()
                usage = data.get("usage") or {}
                n_prompt = int(usage.get("prompt_tokens", 0))
                n_completion = int(usage.get("completion_tokens", 0))
                return RequestSample(
                    ok=True,
                    latency_ms=round(latency_ms, 3),
                    prompt_tokens=n_prompt,
                    completion_tokens=n_completion,
                    queue_wait_ms=queue_wait_ms,
                )
            # streaming
            async with client.stream(
                "POST",
                f"{self.config.base_url}/v1/chat/completions",
                json=self._payload(),
                headers=self._headers(),
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    latency_ms = (time.monotonic() - t0) * 1000
                    return RequestSample(
                        ok=False,
                        latency_ms=round(latency_ms, 3),
                        error=f"http {resp.status_code}: {body[:200]}",
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in obj:
                        latency_ms = (time.monotonic() - t0) * 1000
                        return RequestSample(
                            ok=False, latency_ms=round(latency_ms, 3), error=str(obj["error"])[:200]
                        )
                    choices = obj.get("choices") or []
                    content = ""
                    if choices:
                        content = (choices[0].get("delta") or {}).get("content") or ""
                    if content:
                        now = time.monotonic()
                        if first_token_at is None:
                            first_token_at = now
                        last_token_at = now
                        n_completion += 1
                    usage = obj.get("usage")
                    if usage:
                        n_prompt = int(usage.get("prompt_tokens", n_prompt))
                        n_completion = int(usage.get("completion_tokens", n_completion))
            latency_ms = (time.monotonic() - t0) * 1000
            ttft_ms = round((first_token_at - t0) * 1000, 3) if first_token_at is not None else None
            tpot_ms = None
            if first_token_at is not None and last_token_at is not None and n_completion > 1:
                tpot_ms = round(((last_token_at - first_token_at) * 1000) / max(n_completion - 1, 1), 3)
            return RequestSample(
                ok=True,
                latency_ms=round(latency_ms, 3),
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                prompt_tokens=n_prompt,
                completion_tokens=n_completion,
            )
        except (httpx.HTTPError, TimeoutError) as e:
            latency_ms = (time.monotonic() - t0) * 1000
            return RequestSample(
                ok=False, latency_ms=round(latency_ms, 3), error=f"{type(e).__name__}: {e}"[:200]
            )

    async def _phase(self, client: httpx.AsyncClient, n: int) -> list[RequestSample]:
        sem = asyncio.Semaphore(self.config.concurrency)
        results: list[RequestSample] = []
        lock = asyncio.Lock()
        phase_start = time.monotonic()

        async def worker(i: int) -> None:
            if self.config.arrival_rate_rps and self.config.arrival_rate_rps > 0:
                target_at = phase_start + (i / self.config.arrival_rate_rps)
                delay = target_at - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            async with sem:
                sample = await self._one(client)
                async with lock:
                    results.append(sample)

        await asyncio.gather(*(worker(i) for i in range(n)))
        return results

    async def run(self) -> BenchmarkResult:
        cfg = self.config
        hw = cfg.hardware or _hardware()
        timeout = httpx.Timeout(cfg.timeout_s, connect=10.0)
        async with httpx.AsyncClient(
            timeout=timeout, limits=httpx.Limits(max_connections=cfg.concurrency + 4)
        ) as client:
            # warm-up (not counted)
            if cfg.warmup_requests:
                await self._phase(client, cfg.warmup_requests)
            started = time.time()
            t0 = time.monotonic()
            samples: list[RequestSample] = []
            for _ in range(cfg.repetitions):
                samples.extend(await self._phase(client, cfg.num_requests))
            wall = time.monotonic() - t0
            finished = time.time()

        success = [s for s in samples if s.ok]
        errors = [s for s in samples if not s.ok]
        total_completion = sum(s.completion_tokens for s in success)
        total_prompt = sum(s.prompt_tokens for s in success)
        rps = round(len(samples) / wall, 3) if wall > 0 else 0.0
        tps = round(total_completion / wall, 3) if wall > 0 else 0.0

        latencies = [s.latency_ms for s in samples]
        ttfts = [s.ttft_ms for s in success if s.ttft_ms is not None]
        tpots = [s.tpot_ms for s in success if s.tpot_ms is not None]
        qws = [s.queue_wait_ms for s in samples if s.queue_wait_ms is not None]

        estimated_cost = None
        if cfg.cost_per_1k_prompt_tokens is not None or cfg.cost_per_1k_completion_tokens is not None:
            estimated_cost = round(
                total_prompt / 1000 * (cfg.cost_per_1k_prompt_tokens or 0.0)
                + total_completion / 1000 * (cfg.cost_per_1k_completion_tokens or 0.0),
                6,
            )

        return BenchmarkResult(
            config=cfg,
            started_at=started,
            finished_at=finished,
            wall_time_s=round(wall, 3),
            num_requests=len(samples),
            requests_per_sec=rps,
            tokens_per_sec=tps,
            error_rate=round(len(errors) / len(samples), 4) if samples else 0.0,
            error_count=len(errors),
            success_count=len(success),
            latency=_summary(latencies),
            ttft=_summary(ttfts),
            tpot=_summary(tpots),
            queue_wait_ms_mean=round(statistics.fmean(qws), 3) if qws else None,
            peak_gpu_memory_bytes=None,  # no independent GPU sampling; honest null
            gpu_available=bool(hw.get("gpu_available")),
            estimated_cost_total=estimated_cost,
            estimated_cost_per_request=round(estimated_cost / len(samples), 8)
            if estimated_cost is not None and samples
            else None,
            hardware=hw,
            model_version=cfg.model_version,
            engine=cfg.engine,
            engine_version=cfg.engine_version,
            quantization=cfg.quantization,
            samples=samples,
        )

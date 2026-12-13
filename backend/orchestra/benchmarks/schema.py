"""Benchmark schemas. Unknown metrics are None — never fabricated."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkConfig(BaseModel):
    # target
    base_url: str = "http://127.0.0.1:8001"
    model: str = "mock-model"
    api_key: str | None = None  # from caller; never logged
    # load shape
    concurrency: int = Field(default=8, ge=1)
    num_requests: int = Field(default=64, ge=1)
    prompt_length_tokens: int = Field(default=128, ge=1)
    generation_length_tokens: int = Field(default=64, ge=1)
    arrival_rate_rps: float | None = None  # None = burst (all at once, bounded by concurrency)
    streaming: bool = False
    # methodology
    warmup_requests: int = Field(default=4, ge=0)
    repetitions: int = Field(default=1, ge=1)
    timeout_s: float = 120.0
    # metadata for reproducibility (recorded, not invented)
    backend_label: str = "orchestra"
    engine: str | None = None
    engine_version: str | None = None
    model_version: str | None = None
    quantization: str | None = None
    hardware: dict | None = None
    cost_per_1k_prompt_tokens: float | None = None
    cost_per_1k_completion_tokens: float | None = None


class RequestSample(BaseModel):
    ok: bool
    latency_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    queue_wait_ms: float | None = None
    error: str | None = None


class MetricSummary(BaseModel):
    count: int = 0
    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None


class BenchmarkResult(BaseModel):
    config: BenchmarkConfig
    # experiment metadata
    started_at: float
    finished_at: float
    wall_time_s: float
    num_requests: int
    # throughput / accuracy
    requests_per_sec: float
    tokens_per_sec: float
    error_rate: float
    error_count: int
    success_count: int
    # latency
    latency: MetricSummary
    ttft: MetricSummary
    tpot: MetricSummary
    queue_wait_ms_mean: float | None = None
    # resources / cost (None if unknown / no GPU)
    peak_gpu_memory_bytes: int | None = None
    gpu_available: bool = False
    estimated_cost_total: float | None = None
    estimated_cost_per_request: float | None = None
    # environment reproducibility
    hardware: dict | None = None
    model_version: str | None = None
    engine: str | None = None
    engine_version: str | None = None
    quantization: str | None = None
    # raw
    samples: list[RequestSample] = Field(default_factory=list)

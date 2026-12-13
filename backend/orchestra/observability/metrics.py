"""Prometheus metrics. Low-cardinality labels only (no request_id/user as labels)."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

REQUESTS_TOTAL = Counter(
    "orchestra_requests_total", "Total inference requests.", ["route", "model", "backend", "status"]
)
REQUEST_DURATION = Histogram(
    "orchestra_request_duration_seconds", "End-to-end request latency.", ["route", "model", "backend"], buckets=_LATENCY_BUCKETS
)
TTFT = Histogram("orchestra_ttft_seconds", "Time to first token.", ["model", "backend"], buckets=_LATENCY_BUCKETS)
TPOT = Histogram("orchestra_tpot_seconds", "Time per output token.", ["model", "backend"], buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0))
TOKENS_TOTAL = Counter("orchestra_tokens_total", "Tokens processed.", ["model", "backend", "direction"])
IN_FLIGHT = Gauge("orchestra_in_flight", "In-flight requests.", ["model", "backend"])
QUEUE_DEPTH = Gauge("orchestra_queue_depth", "Scheduler queue depth.", ["scheduler"])
QUEUE_WAIT = Histogram("orchestra_queue_wait_seconds", "Time waiting in scheduler queue.", ["model", "backend"], buckets=_LATENCY_BUCKETS)
ERRORS_TOTAL = Counter("orchestra_errors_total", "Errors.", ["model", "backend", "code"])
BACKEND_HEALTH = Gauge("orchestra_backend_health", "Backend health (1=healthy,0.5=degraded,0=unhealthy,0.25=unknown).", ["model", "backend", "engine"])
KV_CACHE_USAGE = Gauge("orchestra_kv_cache_usage", "KV-cache utilization (0..1).", ["model", "backend"])
PREFIX_CACHE_HIT_RATE = Gauge("orchestra_prefix_cache_hit_rate", "Prefix-cache hit rate (0..1).", ["model", "backend"])
BACKEND_NUM_RUNNING = Gauge("orchestra_backend_num_running", "Backend running requests.", ["model", "backend"])
BACKEND_NUM_WAITING = Gauge("orchestra_backend_num_waiting", "Backend waiting requests.", ["model", "backend"])
BACKEND_GEN_THROUGHPUT = Gauge("orchestra_backend_gen_throughput_toks_per_s", "Backend generation throughput.", ["model", "backend"])
CIRCUIT_STATE = Gauge("orchestra_circuit_state", "Circuit breaker (0=closed,1=open,0.5=half_open).", ["model", "backend"])
HOST_CPU_PERCENT = Gauge("orchestra_host_cpu_percent", "Host CPU utilization.")
HOST_MEMORY_BYTES = Gauge("orchestra_host_memory_bytes", "Host memory.", ["kind"])
GPU_UTILIZATION = Gauge("orchestra_gpu_utilization_percent", "GPU utilization.", ["gpu"])
GPU_MEMORY_BYTES = Gauge("orchestra_gpu_memory_bytes", "GPU memory.", ["gpu", "kind"])

_HEALTH_VALUE = {"healthy": 1.0, "degraded": 0.5, "unhealthy": 0.0, "unknown": 0.25}


def health_value(health: str) -> float:
    return _HEALTH_VALUE.get(health, 0.25)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST

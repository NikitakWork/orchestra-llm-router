"""Benchmark report generation: JSON, CSV, Markdown."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from orchestra.benchmarks.schema import BenchmarkResult


def to_json(result: BenchmarkResult, *, include_samples: bool = True) -> str:
    data = result.model_dump()
    if not include_samples:
        data.pop("samples", None)
    return json.dumps(data, indent=2, ensure_ascii=False)


def to_csv(result: BenchmarkResult) -> str:
    buf = io.StringIO()
    fields = ["ok", "latency_ms", "ttft_ms", "tpot_ms", "prompt_tokens", "completion_tokens", "queue_wait_ms", "error"]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for s in result.samples:
        writer.writerow({k: getattr(s, k) for k in fields})
    return buf.getvalue()


def to_markdown(result: BenchmarkResult) -> str:
    c = result.config
    lat = result.latency
    ttft = result.ttft
    tpot = result.tpot

    def f(v: float | None, unit: str = "ms", digits: int = 2) -> str:
        return "n/a" if v is None else f"{round(v, digits)}{unit}"

    lines = [
        f"# Benchmark report — {c.model}",
        "",
        f"- **Backend**: {c.backend_label}  ·  **Engine**: {result.engine or 'unknown'} {result.engine_version or ''}".rstrip(),
        f"- **Model version**: {result.model_version or 'unknown'}  ·  **Quantization**: {result.quantization or 'unknown'}",
        f"- **Streaming**: {c.streaming}  ·  **Concurrency**: {c.concurrency}  ·  **Prompt len**: {c.prompt_length_tokens} tok  ·  **Gen len**: {c.generation_length_tokens} tok",
        f"- **Arrival rate**: {c.arrival_rate_rps or 'burst'} rps  ·  **Warmup**: {c.warmup_requests}  ·  **Repetitions**: {c.repetitions}",
        f"- **Requests**: {result.num_requests}  ·  **Wall time**: {result.wall_time_s}s  ·  **Success**: {result.success_count}  ·  **Errors**: {result.error_count}",
        "",
        "## Throughput & accuracy",
        "",
        f"- **Requests/sec**: {result.requests_per_sec}",
        f"- **Tokens/sec**: {result.tokens_per_sec}",
        f"- **Error rate**: {round(result.error_rate * 100, 2)}%",
        f"- **Queue wait (mean)**: {f(result.queue_wait_ms_mean)}",
        f"- **Estimated cost (total)**: {result.estimated_cost_total if result.estimated_cost_total is not None else 'n/a'}",
        f"- **Peak GPU memory**: {result.peak_gpu_memory_bytes if result.peak_gpu_memory_bytes is not None else 'n/a (no CUDA GPU measured)'}",
        "",
        "## Latency",
        "",
        "| metric | p50 | p95 | p99 | mean | min | max |",
        "|---|---|---|---|---|---|---|",
        f"| total | {f(lat.p50_ms)} | {f(lat.p95_ms)} | {f(lat.p99_ms)} | {f(lat.mean_ms)} | {f(lat.min_ms)} | {f(lat.max_ms)} |",
        f"| TTFT | {f(ttft.p50_ms)} | {f(ttft.p95_ms)} | {f(ttft.p99_ms)} | {f(ttft.mean_ms)} | {f(ttft.min_ms)} | {f(ttft.max_ms)} |",
        f"| TPOT | {f(tpot.p50_ms)} | {f(tpot.p95_ms)} | {f(tpot.p99_ms)} | {f(tpot.mean_ms)} | {f(tpot.min_ms)} | {f(tpot.max_ms)} |",
        "",
        "## Hardware / environment",
        "",
        "```json",
        json.dumps(result.hardware or {}, indent=2),
        "```",
        "",
        "_Numbers are measured from this run; nothing is fabricated. Unknown values shown as n/a._",
    ]
    return "\n".join(lines)


def write_reports(result: BenchmarkResult, out_dir: str | Path, stem: str = "benchmark") -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    csv_path = out / f"{stem}.csv"
    md_path = out / f"{stem}.md"
    json_path.write_text(to_json(result), encoding="utf-8")
    csv_path.write_text(to_csv(result), encoding="utf-8")
    md_path.write_text(to_markdown(result), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}

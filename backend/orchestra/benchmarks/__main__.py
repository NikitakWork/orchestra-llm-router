"""CLI entry point: ``python -m orchestra.benchmarks``.

Runs a reproducible benchmark against an ORCHESTRA (or OpenAI-compatible)
endpoint and writes JSON / CSV / Markdown reports.

Example:

    python -m orchestra.benchmarks \
        --base-url http://127.0.0.1:8001 \
        --model mock-model \
        --concurrency 8 \
        --num-requests 64 \
        --prompt-length 128 \
        --generation-length 64 \
        --streaming \
        --out-dir reports/run_01

Configuration can also be supplied via a YAML/JSON config file with
``--config``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from orchestra.benchmarks.report import write_reports
from orchestra.benchmarks.runner import BenchmarkRunner
from orchestra.benchmarks.schema import BenchmarkConfig


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m orchestra.benchmarks",
        description="ORCHESTRA benchmark runner.",
    )
    p.add_argument("--base-url", default=None, help="Target base URL (default http://127.0.0.1:8001).")
    p.add_argument("--model", default=None, help="Model id to benchmark.")
    p.add_argument("--api-key", default=None, help="Bearer API key (if auth enabled).")
    p.add_argument("--concurrency", type=int, default=None, help="Concurrent requests.")
    p.add_argument("--num-requests", type=int, default=None, help="Total requests.")
    p.add_argument("--prompt-length", type=int, default=None, help="Prompt length (tokens).")
    p.add_argument("--generation-length", type=int, default=None, help="Generation length (tokens).")
    p.add_argument(
        "--arrival-rate",
        type=float,
        default=None,
        help="Requests per second (None = burst).",
    )
    p.add_argument("--streaming", action="store_true", default=None, help="Streaming mode.")
    p.add_argument("--warmup", type=int, default=None, help="Warm-up requests (not counted).")
    p.add_argument("--repetitions", type=int, default=None, help="Repetitions.")
    p.add_argument("--timeout", type=float, default=None, help="Per-request timeout (s).")
    p.add_argument("--out-dir", default="reports", help="Output directory for reports.")
    p.add_argument("--stem", default="benchmark", help="Report file stem.")
    p.add_argument(
        "--config",
        default=None,
        help="YAML/JSON config file (overrides defaults).",
    )
    p.add_argument("--engine", default=None, help="Engine name (metadata).")
    p.add_argument("--engine-version", default=None, help="Engine version (metadata).")
    p.add_argument("--model-version", default=None, help="Model version (metadata).")
    p.add_argument("--quantization", default=None, help="Quantization (metadata).")
    return p


def _load_config_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"benchmark config file {p} must contain a mapping")
    return dict(data)


def build_config(args: argparse.Namespace) -> BenchmarkConfig:
    merged: dict[str, Any] = {}
    if args.config:
        merged.update(_load_config_file(args.config))

    cli_overrides = {
        "base_url": args.base_url,
        "model": args.model,
        "api_key": args.api_key,
        "concurrency": args.concurrency,
        "num_requests": args.num_requests,
        "prompt_length_tokens": args.prompt_length,
        "generation_length_tokens": args.generation_length,
        "arrival_rate_rps": args.arrival_rate,
        "streaming": args.streaming,
        "warmup_requests": args.warmup,
        "repetitions": args.repetitions,
        "timeout_s": args.timeout,
        "engine": args.engine,
        "engine_version": args.engine_version,
        "model_version": args.model_version,
        "quantization": args.quantization,
    }
    for key, val in cli_overrides.items():
        if val is not None:
            merged[key] = val

    return BenchmarkConfig(**merged)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = build_config(args)

    runner = BenchmarkRunner(cfg)

    result = asyncio.run(runner.run())

    paths = write_reports(result, args.out_dir, args.stem)
    print(
        f"Benchmark complete: {result.success_count}/{result.num_requests} success, "
        f"{result.requests_per_sec} req/s, {result.tokens_per_sec} tok/s, "
        f"error rate {result.error_rate * 100:.2f}%"
    )
    print(f"Reports written: {paths['json']}, {paths['csv']}, {paths['markdown']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

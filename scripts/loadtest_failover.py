#!/usr/bin/env python3
"""Small load run with one backend taken out mid-run.

Two backends, N requests at fixed concurrency. When ~half of the requests have been
issued, one backend is disabled, then the run continues. Reports success rate,
p50/p95 latency and the time until traffic is served only by the surviving backend.

Modes:
  simulate    POST /v1/backends/{model}/{backend}/simulate-failure  (needs
              ORCHESTRA_ENABLE_SIMULATE_FAILURE=true on the gateway). The router pre-excludes the
              node, so in-flight failures are rare; this measures routing-away time.
  kill-proxy  start scripts/tcpproxy.py in front of Ollama for the target backend and kill it
              mid-run (gateway must use scripts/models.loadtest.yaml). Real connection failures:
              exercises in-flight failover and the circuit breaker.

Usage:
  python scripts/loadtest_failover.py --mode simulate --requests 100 --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="orchestra-local")
    ap.add_argument("--target", default="ollama-fast", help="backend to disable mid-run")
    ap.add_argument("--survivor", default="ollama-quality")
    ap.add_argument("--mode", choices=["simulate", "kill-proxy"], default="simulate")
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--policy", default="fairness", help="fairness spreads load over both backends before the failure")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    fail_at = a.requests // 2
    proxy: subprocess.Popen | None = None
    t_run0 = time.monotonic()
    state = {"issued": 0, "t_fail": None, "fail_call_ms": None}
    rows: list[dict] = []

    async with httpx.AsyncClient(base_url=a.base_url, timeout=180, headers=headers) as c:
        r = await c.put("/v1/router/policy", json={"policy": a.policy})
        r.raise_for_status()
        if a.mode == "kill-proxy":
            proxy = subprocess.Popen([sys.executable, str(HERE / "tcpproxy.py"), "11435", "11434"])
            await asyncio.sleep(1.0)

        async def disable() -> None:
            t0 = time.monotonic()
            if a.mode == "simulate":
                resp = await c.post(
                    f"/v1/backends/{a.model}/{a.target}/simulate-failure", json={"failed": True}
                )
                resp.raise_for_status()
            else:
                assert proxy is not None
                proxy.kill()
                proxy.wait()
            state["fail_call_ms"] = round((time.monotonic() - t0) * 1000, 1)
            state["t_fail"] = time.monotonic()

        lock = asyncio.Lock()
        sem = asyncio.Semaphore(a.concurrency)

        async def one(i: int) -> None:
            async with sem:
                async with lock:
                    state["issued"] += 1
                    if state["issued"] == fail_at:
                        await disable()
                t0 = time.monotonic()
                after_fail = state["t_fail"] is not None
                row = {"i": i, "t_start": t0, "after_fail": after_fail}
                try:
                    resp = await c.post(
                        "/v1/chat/completions",
                        json={
                            "model": a.model,
                            "messages": [{"role": "user", "content": f"Reply with the number {i}."}],
                            "max_tokens": a.max_tokens,
                        },
                    )
                    row.update(
                        status=resp.status_code,
                        backend=resp.headers.get("x-orchestra-backend"),
                        failover=resp.headers.get("x-orchestra-failover") == "true",
                    )
                except httpx.HTTPError as e:
                    row.update(status=0, backend=None, failover=False, error=type(e).__name__)
                row["lat_ms"] = (time.monotonic() - t0) * 1000
                row["t_end"] = time.monotonic()
                rows.append(row)

        await asyncio.gather(*(one(i) for i in range(a.requests)))

        if a.mode == "simulate":
            await c.post(f"/v1/backends/{a.model}/{a.target}/simulate-failure", json={"failed": False})
        if proxy is not None and proxy.poll() is None:
            proxy.kill()

    ok = [r for r in rows if r["status"] == 200]
    lat = [r["lat_ms"] for r in ok]
    t_fail = state["t_fail"]
    # Requests that STARTED after the target went down.
    post = sorted((r for r in rows if r["t_start"] >= t_fail), key=lambda r: r["t_start"])
    first_surv = next((r for r in post if r["status"] == 200 and r["backend"] == a.survivor), None)
    # Time until every request issued from then on is served by the survivor (no more target hits).
    last_target_ok = max(
        (r["t_end"] for r in rows if r["backend"] == a.target and r["t_start"] >= t_fail), default=None
    )
    summary = {
        "mode": a.mode,
        "policy": a.policy,
        "requests": a.requests,
        "concurrency": a.concurrency,
        "success": len(ok),
        "failed": len(rows) - len(ok),
        "success_rate_pct": round(100 * len(ok) / len(rows), 2),
        "latency_ms_p50": round(pct(lat, 50), 1),
        "latency_ms_p95": round(pct(lat, 95), 1),
        "latency_ms_mean": round(statistics.fmean(lat), 1) if lat else None,
        "by_backend_total": {b: sum(1 for r in ok if r["backend"] == b) for b in {r["backend"] for r in ok}},
        "by_backend_started_after_failure": {
            b: sum(1 for r in post if r["backend"] == b) for b in {r["backend"] for r in post}
        },
        "failover_responses": sum(1 for r in ok if r["failover"]),
        "failure_call_ms": state["fail_call_ms"],
        "failure_to_first_survivor_response_ms": (
            round((first_surv["t_end"] - t_fail) * 1000, 1) if first_surv else None
        ),
        "failure_to_last_target_served_request_ms": (
            round((last_target_ok - t_fail) * 1000, 1) if last_target_ok else None
        ),
        "errors": sorted({str(r.get("error") or r["status"]) for r in rows if r["status"] != 200}),
        "wall_s": round(time.monotonic() - t_run0, 1),
    }
    print(json.dumps(summary, indent=2))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

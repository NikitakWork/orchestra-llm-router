"""Resource + cache observability.

Collects host CPU/memory/network, optional GPU telemetry (NVML if present),
backend health, KV-cache utilization and prefix-cache hit rates from
engine-native telemetry. Does NOT implement independent GPU memory allocation
or KV-cache transfer. Unknown values are None.
"""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field

import psutil

from orchestra.adapters.base import BackendMetrics
from orchestra.registry.registry import ModelRegistry


@dataclass
class GpuInfo:
    index: int
    name: str | None = None
    utilization_percent: float | None = None
    memory_total_bytes: int | None = None
    memory_used_bytes: int | None = None
    memory_free_bytes: int | None = None


@dataclass
class HostResources:
    cpu_percent: float | None = None
    cpu_count: int | None = None
    memory_total_bytes: int | None = None
    memory_used_bytes: int | None = None
    memory_available_bytes: int | None = None
    network_bytes_sent: int | None = None
    network_bytes_recv: int | None = None
    disk_total_bytes: int | None = None
    disk_free_bytes: int | None = None
    gpus: list[GpuInfo] = field(default_factory=list)
    gpu_available: bool = False


def _gpu_info() -> tuple[list[GpuInfo], bool]:
    """Best-effort NVML. Returns ([], False) when no CUDA GPU / NVML present."""

    try:
        import pynvml  # type: ignore
    except ImportError:
        return [], False
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - NVML optional; no GPU is not an error
        return [], False
    gpus: list[GpuInfo] = []
    try:
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpus.append(
                GpuInfo(
                    index=i,
                    name=name,
                    utilization_percent=float(util.gpu),
                    memory_total_bytes=int(mem.total),
                    memory_used_bytes=int(mem.used),
                    memory_free_bytes=int(mem.free),
                )
            )
    except Exception:  # noqa: BLE001 - NVML optional; no GPU is not an error
        return gpus, bool(gpus)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001, S110 - shutdown failure is non-fatal
            pass
    return gpus, bool(gpus)


class ResourceMonitor:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self._last_net = psutil.net_io_counters()

    def host(self) -> HostResources:
        vm = psutil.virtual_memory()
        net = psutil.net_io_counters()
        disk = shutil.disk_usage("/")
        gpus, gpu_available = _gpu_info()
        return HostResources(
            cpu_percent=psutil.cpu_percent(interval=None),
            cpu_count=psutil.cpu_count(),
            memory_total_bytes=vm.total,
            memory_used_bytes=vm.used,
            memory_available_bytes=vm.available,
            network_bytes_sent=net.bytes_sent if net else None,
            network_bytes_recv=net.bytes_recv if net else None,
            disk_total_bytes=disk.total,
            disk_free_bytes=disk.free,
            gpus=gpus,
            gpu_available=gpu_available,
        )

    async def backends(self) -> dict[str, BackendMetrics]:
        out: dict[str, BackendMetrics] = {}
        tasks: list[asyncio.Task] = []
        keys: list[str] = []
        for model in await self.registry.list_models():
            for backend in model.backends:
                adapter = self.registry.adapter_for(model, backend)
                key = f"{model.model_id}:{backend.id}"
                keys.append(key)
                tasks.append(asyncio.create_task(adapter.metrics()))
        if not tasks:
            return out
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for key, res in zip(keys, results, strict=False):
            out[key] = res if isinstance(res, BackendMetrics) else BackendMetrics(raw={"error": str(res)})
        return out

"""Model registry schema (Pydantic v2)."""

from __future__ import annotations

import ipaddress
import os
import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import Url, ValidationError


class Engine(str, Enum):
    VLLM = "vllm"
    SGLANG = "sglang"
    MOCK = "mock"
    OLLAMA = "ollama"  # extra real local backend; not required by spec


class Quantization(str, Enum):
    NONE = "none"
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    INT4 = "int4"
    Q4_K_M = "q4_k_m"
    Q5_K_M = "q5_k_m"
    Q8_0 = "q8_0"
    AWQ = "awq"
    GPTQ = "gptq"
    GGUF = "gguf"
    UNKNOWN = "unknown"


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    EMBEDDING = "embedding"


class Availability(str, Enum):
    AVAILABLE = "available"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class Capability(str, Enum):
    STREAMING = "streaming"
    TOOL_CALLING = "tool_calling"
    VISION = "vision"
    JSON_MODE = "json_mode"
    FUNCTION_CALLING = "function_calling"
    EMBEDDINGS = "embeddings"
    REASONING = "reasoning"
    PREFIX_CACHE = "prefix_cache"


class PerformanceProfile(BaseModel):
    """Measured performance. Fields are None until measured — never fabricated."""

    model_config = ConfigDict(extra="allow")

    ttft_ms_p50: float | None = None
    tpot_ms_p50: float | None = None
    tokens_per_sec: float | None = None
    requests_per_sec: float | None = None
    measured_at: float | None = None
    source: str | None = None  # e.g. "benchmark:<report_id>"


class BackendInstance(BaseModel):
    """A single serving backend instance for a model."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    engine: Engine
    endpoint: str = Field(min_length=1)  # base URL, e.g. http://host:8000
    api_key_env: str | None = None  # name of env var holding a key; never the key itself
    backend_model: str | None = None  # model name as known by the backend
    concurrency_limit: int = Field(default=16, ge=1)
    weight: float = Field(default=1.0, ge=0.0)
    cost_per_1k_prompt_tokens: float | None = None
    cost_per_1k_completion_tokens: float | None = None
    health: HealthStatus = HealthStatus.UNKNOWN
    availability: Availability = Availability.UNKNOWN
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, v: str) -> str:
        """Validate endpoint URL - allow http/https for real backends, mock:// for testing.

        Blocks SSRF targets: localhost, private/loopback/link-local IPs (including IPv6
        and IPv4-mapped IPv6), and cloud metadata endpoints.
        """
        try:
            parsed = Url(v)
        except ValidationError as e:
            raise ValueError(f"endpoint must be a valid URL with scheme http, https, or mock: {v}") from e

        if parsed.scheme not in ("http", "https", "mock"):
            raise ValueError(f"endpoint scheme must be http, https, or mock, got '{parsed.scheme}'")

        host = parsed.host
        if not host:
            raise ValueError("endpoint must have a host")

        if parsed.scheme == "mock":
            return v

        normalized_host = host.strip("[]").rstrip(".").lower()
        allow_private = os.environ.get("ORCHESTRA_ALLOW_PRIVATE_ENDPOINTS", "").lower() in ("1", "true", "yes")

        blocked_hosts = {
            "169.254.169.254",  # AWS metadata
            "metadata.google.internal",  # GCP metadata
            "metadata.azure.com",  # Azure metadata
        }
        if not allow_private:
            blocked_hosts |= {"localhost", "127.0.0.1", "0.0.0.0", "::1", "::"}
        if normalized_host in blocked_hosts or (
            not allow_private and normalized_host.endswith(".localhost")
        ):
            raise ValueError(f"endpoint host '{host}' is blocked (SSRF protection)")

        try:
            ip = ipaddress.ip_address(normalized_host)
        except ValueError:
            # Not an IP address (hostname), that's fine
            return v

        ips_to_check = [ip]
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ips_to_check.append(ip.ipv4_mapped)

        for candidate in ips_to_check:
            if candidate == ipaddress.ip_address("169.254.169.254"):
                raise ValueError(f"endpoint host '{host}' is a metadata IP (SSRF protection)")
            if allow_private:
                continue
            if (
                candidate.is_private
                or candidate.is_loopback
                or candidate.is_link_local
                or candidate.is_unspecified
                or candidate.is_reserved
                or candidate.is_multicast
            ):
                raise ValueError(f"endpoint host '{host}' is a private/reserved IP (SSRF protection)")

        return v


class ModelInfo(BaseModel):
    """A registered model and its backends."""

    model_config = ConfigDict(extra="allow")

    model_id: str = Field(min_length=1)
    version: str = "1.0.0"
    display_name: str | None = None
    capabilities: set[Capability] = Field(default_factory=set)
    modalities: set[Modality] = Field(default_factory=lambda: {Modality.TEXT})
    max_context_tokens: int = Field(default=8192, ge=1)
    max_output_tokens: int | None = None
    quantization: Quantization = Quantization.UNKNOWN
    engine: Engine | None = None
    backends: list[BackendInstance] = Field(default_factory=list)
    performance: PerformanceProfile | None = None
    availability: Availability = Availability.UNKNOWN
    tags: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def backend_model_name(self, backend: BackendInstance) -> str:
        return backend.backend_model or self.model_id

    def supports(self, capability: Capability) -> bool:
        return capability in self.capabilities


class ModelRegistryFile(BaseModel):
    """Top-level YAML schema."""

    model_config = ConfigDict(extra="allow")

    models: list[ModelInfo] = Field(default_factory=list)

"""OpenTelemetry tracing (optional). Disabled unless ``otel_enabled``."""

from __future__ import annotations

from typing import Any

from orchestra.config.settings import Settings


def setup_tracing(settings: Settings, app: Any | None = None) -> None:
    if not settings.otel_enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor  # type: ignore
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        # OTLP exporter / instrumentation not installed; tracing no-op.
        return
    provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
    if settings.otel_endpoint:
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint)))
    trace.set_tracer_provider(provider)
    if app is not None:
        FastAPIInstrumentor.instrument_app(app)

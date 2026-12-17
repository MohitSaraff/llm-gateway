"""OpenTelemetry tracing setup for FastAPI and httpx."""

from __future__ import annotations

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from app.config import Settings

_TRACING_CONFIGURED = False


def configure_tracing(app: FastAPI, settings: Settings) -> None:
    """Configure OpenTelemetry tracing and instrument FastAPI + httpx."""
    global _TRACING_CONFIGURED

    if not settings.otel_enabled:
        return

    if not _TRACING_CONFIGURED:
        resource = Resource.create({"service.name": settings.otel_service_name})
        provider = TracerProvider(resource=resource)

        if settings.otel_exporter_otlp_endpoint:
            exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        elif settings.otel_console_export:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        HTTPXClientInstrumentor().instrument()
        _TRACING_CONFIGURED = True

    FastAPIInstrumentor.instrument_app(app)


def get_tracer(name: str = "llm-gateway") -> trace.Tracer:
    return trace.get_tracer(name)

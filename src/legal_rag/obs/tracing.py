"""
Per-node instrumentation: timing log line + Prometheus histogram + optional OTel span.

OpenTelemetry is enabled only when the [otel] extra is installed AND
OTEL_EXPORTER_OTLP_ENDPOINT is set (works for Jaeger, Tempo, Honeycomb, Langfuse's
OTLP endpoint, …). Otherwise spans are a no-op.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

from legal_rag.llm import usage
from legal_rag.obs.logging import get_logger
from legal_rag.obs.metrics import NODE_SECONDS

logger = get_logger("legal_rag.trace")

_tracer: Any = None


def setup_tracing(service_name: str = "legal-rag") -> bool:
    """Returns True if OTel export was enabled."""
    global _tracer
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the [otel] extra is not installed")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("legal_rag")
    logger.info("OpenTelemetry tracing enabled")
    return True


def span(name: str, **attrs: Any) -> AbstractContextManager[Any]:
    if _tracer is None:
        return nullcontext()
    cm: AbstractContextManager[Any] = _tracer.start_as_current_span(
        name, attributes={k: v for k, v in attrs.items() if v is not None}
    )
    return cm


@contextmanager
def _timed(node: str) -> Iterator[dict[str, Any]]:
    scope = usage.current()
    calls0 = scope.usage.calls if scope else 0
    tok0 = scope.usage.total_tokens if scope else 0
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    with span(f"node.{node}"):
        yield info
    dt = time.perf_counter() - t0
    NODE_SECONDS.labels(node).observe(dt)
    logger.info(
        "node finished",
        extra={
            "node": node,
            "duration_ms": round(dt * 1000, 1),
            "llm_calls": (scope.usage.calls - calls0) if scope else None,
            "tokens": (scope.usage.total_tokens - tok0) if scope else None,
            **info,
        },
    )


def instrument(node: str, fn: Callable[[Any], dict[str, Any]]) -> Callable[[Any], dict[str, Any]]:
    """Wrap a graph node so every execution is timed, logged and (optionally) traced."""

    def wrapped(state: Any) -> dict[str, Any]:
        with _timed(node) as info:
            out = fn(state)
            if "path" in out:
                info["path"] = out["path"]
            if out.get("error"):
                info["error"] = out["error"]
        return out

    wrapped.__name__ = getattr(fn, "__name__", node)
    return wrapped

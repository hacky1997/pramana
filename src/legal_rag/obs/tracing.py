"""
Per-node instrumentation: a timing log line, a Prometheus histogram, and a node span in the
trace (obs/langfuse.py; a no-op unless Langfuse is configured).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from legal_rag.llm import usage
from legal_rag.obs.langfuse import observer
from legal_rag.obs.logging import get_logger
from legal_rag.obs.metrics import NODE_SECONDS

logger = get_logger("legal_rag.trace")


@contextmanager
def _timed(node: str) -> Iterator[dict[str, Any]]:
    scope = usage.current()
    calls0 = scope.usage.calls if scope else 0
    tok0 = scope.usage.total_tokens if scope else 0
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    with observer().node(node) as handle:
        yield info
        handle.update(**info)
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

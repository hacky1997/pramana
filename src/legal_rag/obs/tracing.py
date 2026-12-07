"""
Tracing: one observer interface, any number of trace backends.

Call sites (graph runs, agent tool calls, the LLM meter, node instrumentation) talk to
``observer()`` only. ``setup`` installs an observer per configured backend - Langfuse
(obs/langfuse.py) and LangSmith (obs/langsmith.py) - and fans every call out to all of them.
With none configured, ``NullObserver`` does nothing and the app runs as before.

An observer has: ``query(name, info, question)`` (one per question; the question is sent only
where that backend captures text; its handle gets ``finish(final)``),
``node(name, kind)``, ``tool(name, args, kind)`` (context managers whose handles take
``update(**metadata)``; ``kind`` is the step's most specific type, below),
``generation(call)`` (ended with ``.end(call)``) and ``flush()``.

Also here: per-node instrumentation - a timing log line, a Prometheus histogram, and a node
observation in every trace.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from legal_rag.llm import usage
from legal_rag.obs.logging import get_logger
from legal_rag.obs.metrics import NODE_SECONDS

if TYPE_CHECKING:
    from legal_rag.llm.meter import Call
    from legal_rag.settings import Settings

logger = get_logger("legal_rag.trace")


# What kind of step an observation is, most specific first (Langfuse observation types):
# guardrail (input checks), agent (decides the flow, calls tools), retriever (looks something up,
# changes nothing), evaluator (judges an output), tool (any other action), span (anything else).
StepKind = Literal["span", "agent", "tool", "chain", "retriever", "evaluator", "guardrail"]


@dataclass(frozen=True)
class TraceInfo:
    """Who and what a run is, for its trace. ``user_id`` is a principal hash, never a key."""

    user_id: str | None = None
    session_id: str | None = None
    environment: str | None = None  # overrides the backend's configured environment (evals use "eval")
    tags: Sequence[str] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)


# ── no-op observer (default) ─────────────────────────────────────────────────


class _NullHandle:
    def update(self, **metadata: Any) -> None:
        return None

    def finish(self, final: Mapping[str, Any]) -> None:
        return None


class _NullGeneration:
    def end(self, call: Call) -> None:
        return None


_NULL_HANDLE = _NullHandle()
_NULL_GENERATION = _NullGeneration()


class NullObserver:
    backend = "none"
    enabled = False

    @contextmanager
    def query(self, name: str, info: TraceInfo | None = None, question: str | None = None) -> Iterator[Any]:
        yield _NULL_HANDLE

    @contextmanager
    def node(self, name: str, kind: StepKind = "span") -> Iterator[Any]:
        yield _NULL_HANDLE

    @contextmanager
    def tool(self, name: str, args: Mapping[str, Any], kind: StepKind = "tool") -> Iterator[Any]:
        yield _NULL_HANDLE

    def generation(self, call: Call) -> Any:
        return _NULL_GENERATION

    def flush(self) -> None:
        return None


# ── fan-out: several backends at once ────────────────────────────────────────


class _Handles:
    def __init__(self, handles: Sequence[Any]) -> None:
        self._handles = handles

    def update(self, **metadata: Any) -> None:
        for h in self._handles:
            h.update(**metadata)

    def finish(self, final: Mapping[str, Any]) -> None:
        for h in self._handles:
            h.finish(final)


class _Generations:
    def __init__(self, generations: Sequence[Any]) -> None:
        self._generations = generations

    def end(self, call: Call) -> None:
        for g in self._generations:
            g.end(call)


class FanoutObserver:
    """Sends every call to each backend's observer, in order."""

    enabled = True

    def __init__(self, observers: Sequence[Any]) -> None:
        self.observers = tuple(observers)
        self.backend = "+".join(o.backend for o in self.observers)

    @contextmanager
    def _each(self, method: str, *args: Any) -> Iterator[Any]:
        with ExitStack() as stack:
            yield _Handles([stack.enter_context(getattr(o, method)(*args)) for o in self.observers])

    def query(self, name: str, info: TraceInfo | None = None, question: str | None = None) -> Any:
        return self._each("query", name, info, question)

    def node(self, name: str, kind: StepKind = "span") -> Any:
        return self._each("node", name, kind)

    def tool(self, name: str, args: Mapping[str, Any], kind: StepKind = "tool") -> Any:
        return self._each("tool", name, args, kind)

    def generation(self, call: Call) -> Any:
        return _Generations([o.generation(call) for o in self.observers])

    def flush(self) -> None:
        for o in self.observers:
            o.flush()


# ── registry ─────────────────────────────────────────────────────────────────

_observer: Any = NullObserver()


def observer() -> Any:
    return _observer


def set_observer(obs: Any | None) -> None:
    """Install an observer (None = the no-op one). Used by setup and tests."""
    global _observer
    _observer = obs or NullObserver()


def setup(config: Settings) -> tuple[str, ...]:
    """Install an observer for every configured backend. Returns the backends that are on."""
    from legal_rag.obs import langfuse, langsmith

    found = [o for o in (langfuse.make_observer(config), langsmith.make_observer(config)) if o is not None]
    set_observer(found[0] if len(found) == 1 else FanoutObserver(found) if found else None)
    return tuple(o.backend for o in found)


def shutdown() -> None:
    """Send what is buffered (at server shutdown, CLI exit, end of an eval run)."""
    _observer.flush()


# ── per-node instrumentation ─────────────────────────────────────────────────


@contextmanager
def _timed(node: str, kind: StepKind) -> Iterator[dict[str, Any]]:
    scope = usage.current()
    calls0 = scope.usage.calls if scope else 0
    tok0 = scope.usage.total_tokens if scope else 0
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    with observer().node(node, kind) as handle:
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


def instrument(
    node: str, fn: Callable[[Any], dict[str, Any]], kind: StepKind = "span"
) -> Callable[[Any], dict[str, Any]]:
    """Wrap a graph node so every execution is timed, logged and (optionally) traced."""

    def wrapped(state: Any) -> dict[str, Any]:
        with _timed(node, kind) as info:
            out = fn(state)
            if "path" in out:
                info["path"] = out["path"]
            if out.get("error"):
                info["error"] = out["error"]
        return out

    wrapped.__name__ = getattr(fn, "__name__", node)
    return wrapped

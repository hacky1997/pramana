"""
Langfuse: traces of every question, graph node, LLM call and agent tool call.

Off unless LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are all set and the
``langfuse`` extra is installed (``uv sync --extra langfuse``); otherwise ``NullObserver``
does nothing and the app runs as before. Meant for a self-hosted Langfuse (deploy/DEPLOY.md).

One trace per question:

    rag.query (chain)        user_id = API-key hash, session_id, metadata (index, ...)
      node.<name> (span)     one per graph node
        <task> (generation)  one per LLM call: model, usage_details, provider, attempts
        <tool> (tool)        one per agent tool call: result count, never the text
    scores: verdict (categorical), budget_stopped (boolean)

Cost is computed by Langfuse from its model price table (prices are not kept in code).

Prompt and answer text is NOT sent unless LANGFUSE_CAPTURE_IO=true: the observer never
passes it, and an export-stage mask deletes the input/output attributes from every span as a
second guard. Legal documents and users' questions stay out of the trace store by default.

This is the observability side only. The per-question budget that stops a run is enforced
in-process (llm/usage.py); Langfuse sees spend after the fact.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings

if TYPE_CHECKING:
    from legal_rag.llm.meter import Call

logger = get_logger(__name__)

# Attributes that carry text; deleted at export unless LANGFUSE_CAPTURE_IO=true.
_TEXT_ATTRIBUTES = ("langfuse.observation.input", "langfuse.observation.output", "langfuse.trace.input",
                    "langfuse.trace.output")  # fmt: skip
_TEXT_PREFIXES = ("gen_ai.prompt", "gen_ai.completion", "gen_ai.input", "gen_ai.output")


@dataclass(frozen=True)
class TraceInfo:
    """Who and what a run is, for its trace. ``user_id`` is a principal hash, never a key."""

    user_id: str | None = None
    session_id: str | None = None
    environment: str | None = None  # overrides LANGFUSE_ENVIRONMENT (evals use "eval")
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
    enabled = False
    capture_io = False

    @contextmanager
    def query(self, name: str, info: TraceInfo | None = None) -> Iterator[Any]:
        yield _NULL_HANDLE

    @contextmanager
    def node(self, name: str) -> Iterator[Any]:
        yield _NULL_HANDLE

    @contextmanager
    def tool(self, name: str, args: Mapping[str, Any]) -> Iterator[Any]:
        yield _NULL_HANDLE

    def generation(self, call: Call) -> Any:
        return _NULL_GENERATION

    def flush(self) -> None:
        return None


# ── Langfuse observer ────────────────────────────────────────────────────────


def _meta(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v not in (None, "", [], {})}


class _SpanHandle:
    def __init__(self, span: Any) -> None:
        self._span = span

    def update(self, **metadata: Any) -> None:
        if metadata:
            self._span.update(metadata=_meta(metadata))


class _QueryHandle(_SpanHandle):
    def __init__(self, span: Any, capture_io: bool) -> None:
        super().__init__(span)
        self._capture_io = capture_io

    def finish(self, final: Mapping[str, Any]) -> None:
        """Record the outcome on the trace: path, verdict, usage, and filterable scores."""
        u = dict(final.get("usage") or {})
        u.pop("by_model", None)
        error = final.get("error") or None
        self._span.update(
            metadata=_meta({"path": final.get("path"), "verdict": final.get("verdict"), "error": error,
                            "budget_note": final.get("budget_note"), "llm_provider": final.get("llm_provider"),
                            "usage": u}),
            output=final.get("generation") if self._capture_io else None,
            level="ERROR" if error else None,
        )  # fmt: skip
        if final.get("verdict"):
            self._span.score_trace(name="verdict", value=str(final["verdict"]), data_type="CATEGORICAL")
        self._span.score_trace(name="budget_stopped", value=1 if final.get("budget_note") else 0, data_type="BOOLEAN")


class _Generation:
    def __init__(self, span: Any, capture_io: bool) -> None:
        self._span, self._capture_io = span, capture_io

    def end(self, call: Call) -> None:
        prompt, completion, reasoning, estimated = call.tokens()
        self._span.update(
            usage_details={"input": prompt, "output": completion, "total": prompt + completion},
            metadata=_meta({"provider": call.provider, "kind": call.kind, "outcome": call.outcome,
                            "attempts": call.attempts, "finish_reason": call.finish_reason,
                            "reasoning_tokens": reasoning, "estimated": estimated}),
            output="".join(call.text) if self._capture_io else None,
            level="ERROR" if call.outcome == "error" else None,
        )  # fmt: skip
        self._span.end()


class LangfuseObserver:
    enabled = True

    def __init__(self, client: Any, capture_io: bool) -> None:
        from langfuse import propagate_attributes

        self._client = client
        self._propagate = propagate_attributes
        self.capture_io = capture_io

    @contextmanager
    def query(self, name: str, info: TraceInfo | None = None) -> Iterator[Any]:
        info = info or TraceInfo()
        with (
            self._client.start_as_current_observation(name=name, as_type="chain") as span,
            self._propagate(
                user_id=info.user_id, session_id=info.session_id, environment=info.environment,
                tags=list(info.tags) or None, metadata={k: str(v)[:200] for k, v in info.metadata.items()} or None,
            ),
        ):  # fmt: skip
            yield _QueryHandle(span, self.capture_io)

    @contextmanager
    def node(self, name: str) -> Iterator[Any]:
        with self._client.start_as_current_observation(name=f"node.{name}", as_type="span") as span:
            yield _SpanHandle(span)

    @contextmanager
    def tool(self, name: str, args: Mapping[str, Any]) -> Iterator[Any]:
        # Tool arguments hold the agent's search queries (text from the user's question).
        meta = {"args": dict(args)} if self.capture_io else {"arg_names": sorted(args)}
        with self._client.start_as_current_observation(name=name, as_type="tool", metadata=meta) as span:
            yield _SpanHandle(span)

    def generation(self, call: Call) -> Any:
        # start_observation (not "current"): a generation has no children, and a stream's
        # generator may be resumed in another context, where detaching a current span fails.
        span = self._client.start_observation(
            name=call.task or call.kind, as_type="generation", model=call.model,
            input=call.messages if self.capture_io else None,
        )  # fmt: skip
        return _Generation(span, self.capture_io)

    def flush(self) -> None:
        self._client.flush()


# ── setup ────────────────────────────────────────────────────────────────────

_observer: NullObserver | LangfuseObserver = NullObserver()


def observer() -> NullObserver | LangfuseObserver:
    return _observer


def set_observer(obs: NullObserver | LangfuseObserver | None) -> None:
    """Install an observer (None = the no-op one). Used by setup and tests."""
    global _observer
    _observer = obs or NullObserver()


def _drop_text(*, params: Any) -> Any:
    """Export-stage guard: delete every text-carrying attribute from every span."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for ident, span in params.spans.items():
        drop = tuple(k for k in span.attributes if k in _TEXT_ATTRIBUTES or k.startswith(_TEXT_PREFIXES))
        if drop:
            patches[ident] = OtelSpanPatch(delete_attributes=drop)
    return MaskOtelSpansResult(span_patches=patches)


def build_client(config: Settings, **overrides: Any) -> Any:
    from langfuse import Langfuse

    try:
        release = importlib.metadata.version("legal-rag")
    except importlib.metadata.PackageNotFoundError:
        release = None
    kwargs: dict[str, Any] = dict(
        public_key=config.langfuse_public_key.get_secret_value(),
        secret_key=config.langfuse_secret_key.get_secret_value(),
        base_url=config.langfuse_base_url, environment=config.langfuse_environment, release=release,
        sample_rate=config.langfuse_sample_rate, mask_otel_spans=None if config.langfuse_capture_io else _drop_text,
    )  # fmt: skip
    kwargs.update(overrides)
    return Langfuse(**kwargs)


def setup(config: Settings) -> bool:
    """Turn Langfuse on if it is configured and installed. Returns True if it is on."""
    if not config.langfuse_enabled:
        set_observer(None)
        return False
    try:
        client = build_client(config)
    except ImportError:
        logger.warning("LANGFUSE_* is set but the langfuse package is not installed: uv sync --extra langfuse")
        set_observer(None)
        return False
    set_observer(LangfuseObserver(client, config.langfuse_capture_io))
    logger.info(
        "Langfuse tracing on",
        extra={"langfuse_url": config.langfuse_base_url, "capture_io": config.langfuse_capture_io},
    )
    return True


def shutdown() -> None:
    """Send what is buffered (at server shutdown, CLI exit, end of an eval run)."""
    _observer.flush()

"""
LangSmith: traces of every question, graph node, LLM call and agent tool call.

Off unless LANGSMITH_API_KEY (or LANGCHAIN_API_KEY) and LANGSMITH_PROJECT are set. Installed by
obs/tracing.py next to any other backend.

One trace per question:

    rag.query (chain)          metadata: user_id (API-key hash), session_id, environment, index, ...
      LangGraph (chain)        recorded by LangGraph itself: the graph and one run per node
        <node> (chain)
          <task> (llm)         one per LLM call: model, provider, usage_metadata (tokens)
          <tool> (tool)        one per agent tool call: result count
    feedback: verdict (categorical), budget_stopped (0/1)

LangGraph records its own node runs whenever a LangSmith run is current, so this observer
opens the root, the LLM calls and the tool calls and leaves nodes to LangGraph (no duplicates).

Text (questions, prompts, retrieved passages, answers) is sent only with
LANGSMITH_CAPTURE_IO=true. Otherwise two guards hold: this observer never passes text, and the
client's hide_inputs/hide_outputs keep only non-text fields of every run - LangGraph's node
runs included, which carry the whole graph state.

The SDK's own switches (LANGSMITH_TRACING, LANGCHAIN_TRACING_V2) are overridden at setup, so a
stray environment variable cannot start tracing outside these rules.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from legal_rag.obs.logging import get_logger
from legal_rag.obs.tracing import StepKind, TraceInfo
from legal_rag.settings import Settings

if TYPE_CHECKING:
    from legal_rag.llm.meter import Call

logger = get_logger(__name__)

# The SDK's auto-tracing switches; set to "true", LangGraph would trace with the SDK's defaults.
SDK_TRACING_VARS = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")
# Run outputs that carry no text: kept when text capture is off.
_SAFE_OUTPUTS = frozenset({"usage_metadata", "verdict", "path", "usage", "llm_provider", "n_results"})


def _no_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {}


def _safe_outputs(outputs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in outputs.items() if k in _SAFE_OUTPUTS}


def _meta(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v not in (None, "", [], {})}


class _NullHandle:
    def update(self, **metadata: Any) -> None:
        return None

    def finish(self, final: Mapping[str, Any]) -> None:
        return None


class _NullGeneration:
    def end(self, call: Call) -> None:
        return None


class _RunHandle:
    def __init__(self, run: Any) -> None:
        self._run = run

    def update(self, **metadata: Any) -> None:
        if metadata := _meta(metadata):
            self._run.add_metadata(metadata)


class _QueryHandle(_RunHandle):
    def __init__(self, run: Any, client: Any, capture_io: bool, project_id: Any) -> None:
        super().__init__(run)
        self._client, self._capture_io, self._project_id = client, capture_io, project_id

    def finish(self, final: Mapping[str, Any]) -> None:
        """Record the outcome on the root run, and the verdict and budget stop as feedback."""
        u = dict(final.get("usage") or {})
        u.pop("by_model", None)
        outputs = _meta({"verdict": final.get("verdict"), "path": final.get("path"), "usage": u,
                         "llm_provider": final.get("llm_provider")})  # fmt: skip
        if self._capture_io:
            outputs["answer"] = final.get("generation")
        self._run.add_outputs(outputs)
        if final.get("budget_note"):
            self._run.add_metadata({"budget_note": final["budget_note"]})
        if final.get("error"):
            self._run.add_metadata({"error": str(final["error"])[:200]})
        # trace_id lets the SDK send feedback in its background batch, off the request path.
        ids = {"run_id": self._run.id, "trace_id": self._run.trace_id, "session_id": self._project_id}
        if final.get("verdict"):
            self._client.create_feedback(key="verdict", value=str(final["verdict"]), **ids)
        self._client.create_feedback(key="budget_stopped", score=1 if final.get("budget_note") else 0, **ids)


class _Generation:
    def __init__(self, run: Any, capture_io: bool) -> None:
        self._run, self._capture_io = run, capture_io

    def end(self, call: Call) -> None:
        prompt, completion, reasoning, estimated = call.tokens()
        usage: dict[str, Any] = {
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if reasoning:
            usage["output_token_details"] = {"reasoning": reasoning}
        outputs: dict[str, Any] = {"usage_metadata": usage}
        if self._capture_io:
            outputs["output"] = "".join(call.text)
        self._run.add_metadata(_meta({"outcome": call.outcome, "attempts": call.attempts,
                                      "finish_reason": call.finish_reason, "estimated": estimated}))  # fmt: skip
        self._run.end(outputs=outputs, error=f"LLM call failed ({call.outcome})" if call.outcome == "error" else None)
        self._run.patch()


class LangSmithObserver:
    backend = "langsmith"
    enabled = True

    def __init__(self, client: Any, project: str, capture_io: bool, project_id: Any = None) -> None:
        self._client, self._project, self.capture_io = client, project, capture_io
        self._project_id = project_id  # feedback names its project by id

    @contextmanager
    def query(self, name: str, info: TraceInfo | None = None, question: str | None = None) -> Iterator[Any]:
        from langsmith.run_helpers import trace, tracing_context

        info = info or TraceInfo()
        metadata = _meta({"user_id": info.user_id, "session_id": info.session_id, "environment": info.environment,
                          **{k: str(v)[:200] for k, v in info.metadata.items()}})  # fmt: skip
        inputs = {"question": question} if self.capture_io else {}
        with (
            tracing_context(client=self._client, project_name=self._project, enabled=True),
            trace(name, "chain", inputs=inputs, client=self._client, project_name=self._project, metadata=metadata,
                  tags=list(info.tags) or None) as run,
        ):  # fmt: skip
            yield _QueryHandle(run, self._client, self.capture_io, self._project_id)

    @contextmanager
    def node(self, name: str, kind: StepKind = "span") -> Iterator[Any]:
        yield _NullHandle()  # LangGraph records the node runs itself

    @contextmanager
    def tool(self, name: str, args: Mapping[str, Any], kind: StepKind = "tool") -> Iterator[Any]:
        from langsmith.run_helpers import get_current_run_tree, trace

        if get_current_run_tree() is None:  # not inside a question: nothing to attach to
            yield _NullHandle()
            return
        # Tool arguments hold the agent's search queries (text from the user's question).
        # Run type stays "tool": LangSmith's "retriever" runs expect documents as output.
        inputs = dict(args) if self.capture_io else {}
        with trace(name, "tool", inputs=inputs, metadata={"arg_names": sorted(args)}) as run:
            yield _RunHandle(run)

    def generation(self, call: Call) -> Any:
        from langsmith.run_helpers import get_current_run_tree

        parent = get_current_run_tree()
        if parent is None:  # an LLM call outside a question (e.g. at ingest) is not traced here
            return _NullGeneration()
        # A child run, not a "current" one: a stream's generator may be resumed in another context.
        run = parent.create_child(
            name=call.task or call.kind, run_type="llm",
            inputs={"messages": list(call.messages)} if self.capture_io else {},
            extra={"metadata": {"ls_provider": call.provider, "ls_model_name": call.model, "kind": call.kind}},
        )  # fmt: skip
        run.post()
        return _Generation(run, self.capture_io)

    def flush(self) -> None:
        self._client.flush()


def client_kwargs(config: Settings) -> dict[str, Any]:
    """The LangSmith client's settings: endpoint, key, sampling and the text mask."""
    capture = config.langsmith_capture_io
    return dict(
        api_url=config.langsmith_endpoint, api_key=config.langsmith_api_key.get_secret_value(),
        hide_inputs=False if capture else _no_inputs, hide_outputs=False if capture else _safe_outputs,
        tracing_sampling_rate=config.langsmith_sample_rate,
    )  # fmt: skip


def build_client(config: Settings) -> Any:
    from langsmith import Client

    return Client(**client_kwargs(config))


def disable_sdk_autotracing() -> None:
    """Turn the SDK's environment-driven tracing off for the whole process (see the module doc)."""
    import langsmith

    stray = [v for v in SDK_TRACING_VARS if os.environ.get(v, "").strip().lower() == "true"]
    if stray:
        logger.warning(
            "LangSmith auto-tracing variables are ignored; LANGSMITH_API_KEY + LANGSMITH_PROJECT turn tracing on",
            extra={"ignored": stray},
        )
    langsmith.configure(enabled=False)


def make_observer(config: Settings) -> LangSmithObserver | None:
    """A LangSmith observer if LangSmith is configured (obs/tracing.py installs it)."""
    disable_sdk_autotracing()
    if not config.langsmith_enabled or not config.langsmith_project:
        return None
    client = build_client(config)
    from langsmith.utils import LangSmithError

    try:  # once, at startup: the project's id, creating the project if it is new
        project_id = client.create_project(config.langsmith_project, upsert=True).id
    except LangSmithError as exc:  # LangSmith unreachable or refusing: trace anyway; feedback lacks the id
        logger.warning("LangSmith project lookup failed; tracing on regardless", extra={"error": str(exc)[:200]})
        project_id = None
    logger.info(
        "LangSmith tracing on",
        extra={"langsmith_url": config.langsmith_endpoint, "project": config.langsmith_project,
               "capture_io": config.langsmith_capture_io},
    )  # fmt: skip
    return LangSmithObserver(client, config.langsmith_project, config.langsmith_capture_io, project_id)

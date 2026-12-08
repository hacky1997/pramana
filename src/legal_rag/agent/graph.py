"""
The agent graph.

    contextualize (follow-ups only) → guard (NeMo input rails) ─blocked/error→ refuse → END
      └→ policy → route ─fast→  fast_retrieve → grade ─YES→ answer
                    │                            └NO→ rewrite (≤ MAX_REWRITE_LOOPS) → fast_retrieve
                    │                            └NO, rewrites used → agent   (escalation)
                    └─agent→ agent ⇄ tools (≤ MAX_AGENT_STEPS, budget) → answer
    answer → verify ─ok→ finalize → END
               └fail→ answer (≤ MAX_VERIFY_ATTEMPTS) → … → finalize

Every loop is bounded, and every node returns instead of raising, so each run reaches END.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from legal_rag.agent.agent_loop import make_agent_nodes
from legal_rag.agent.answer import make_answer_nodes
from legal_rag.agent.common import LLMCaller
from legal_rag.agent.fast_path import make_fast_nodes
from legal_rag.agent.state import AgenticRAGState
from legal_rag.agent.tools import ToolBox
from legal_rag.llm import usage
from legal_rag.llm.prompts import Templates
from legal_rag.obs.logging import get_logger
from legal_rag.obs.metrics import observe_run
from legal_rag.obs.tracing import StepKind, TraceInfo, instrument, observer
from legal_rag.retrieval.embeddings import Embedder
from legal_rag.retrieval.retriever import Retriever, build_retriever
from legal_rag.settings import Settings

logger = get_logger(__name__)

# The kind of step each node is, for traces (obs/tracing.py StepKind); other nodes are "span".
NODE_KINDS: dict[str, StepKind] = {
    "guard": "guardrail",  # refuses off-domain and unsafe questions
    "agent": "agent",  # decides the next tool call
    "fast_retrieve": "retriever",
    "grade": "evaluator",  # judges whether the retrieved passages answer the question
    "verify": "evaluator",  # judges whether the answer is supported by its evidence
}


def make_routes(config: Settings) -> dict[str, Any]:
    def after_guard(state: AgenticRAGState) -> str:
        return "policy" if state.get("guard_verdict") == "passed" else "refuse"

    def after_route(state: AgenticRAGState) -> str:
        return "agent" if state.get("path") == "agent" else "fast_retrieve"

    def after_grade(state: AgenticRAGState) -> str:
        if state.get("grader_decision") == "YES":
            return "answer"
        if int(state.get("loop_count", 0)) < config.max_rewrite_loops:
            return "rewrite"
        if usage.exhausted(reserve_calls=4):
            return "answer"
        return "escalate"

    def after_agent(state: AgenticRAGState) -> str:
        return "answer" if state.get("agent_done") else "tools"

    def after_tools(state: AgenticRAGState) -> str:
        return "answer" if state.get("agent_done") else "agent"

    def after_verify(state: AgenticRAGState) -> str:
        if state.get("verdict") in {"supported", "no_answer", "unverified"}:
            return "finalize"
        if int(state.get("verify_attempts", 0)) >= config.max_verify_attempts or usage.exhausted(reserve_calls=2):
            return "finalize"
        return "answer"

    return {
        "after_guard": after_guard,
        "after_route": after_route,
        "after_grade": after_grade,
        "after_agent": after_agent,
        "after_tools": after_tools,
        "after_verify": after_verify,
    }


def create_agentic_rag_graph(
    config: Settings,
    collection: Any,
    embedder: Embedder,
    templates: Templates,
    retriever: Retriever | None = None,
) -> Any:
    """``retriever``: the index version's retriever (with its persistent lexical sidecar); built
    in memory from ``collection`` when not given."""
    retriever = retriever or build_retriever(config, collection, embedder, persistent=False)
    llm = LLMCaller(templates, config.temperature, config.max_context_chars, config.control_query_chars)
    nodes = {
        **make_fast_nodes(config, retriever, llm),
        **make_agent_nodes(config, ToolBox(config, retriever), templates),
        **make_answer_nodes(config, llm),
    }

    def escalate(state: AgenticRAGState) -> dict[str, Any]:
        reason = (state.get("route_reason") or "") + "; escalated: fast path found no answer"
        return {"path": "agent", "route_reason": reason.lstrip("; ")}

    nodes["escalate"] = escalate
    routes = make_routes(config)

    g = StateGraph(AgenticRAGState)
    for name, fn in nodes.items():
        g.add_node(name, cast(Any, instrument(name, fn, NODE_KINDS.get(name, "span"))))

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "guard")
    g.add_conditional_edges("guard", routes["after_guard"], ["refuse", "policy"])
    g.add_edge("refuse", END)
    g.add_edge("policy", "route")
    g.add_conditional_edges("route", routes["after_route"], ["agent", "fast_retrieve"])
    g.add_edge("fast_retrieve", "grade")
    g.add_conditional_edges("grade", routes["after_grade"], ["answer", "rewrite", "escalate"])
    g.add_edge("rewrite", "fast_retrieve")
    g.add_edge("escalate", "agent")
    g.add_conditional_edges("agent", routes["after_agent"], ["answer", "tools"])
    g.add_conditional_edges("tools", routes["after_tools"], ["answer", "agent"])
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", routes["after_verify"], ["finalize", "answer"])
    g.add_edge("finalize", END)

    app = g.compile()
    logger.info("Agent graph compiled.")
    return app


def run_query(app: Any, state: dict[str, Any], config: Settings, trace: TraceInfo | None = None) -> dict[str, Any]:
    """Run one query inside a fresh budget scope and trace; attach usage to the result."""
    t0 = time.perf_counter()
    with usage.run_scope(config) as scope, observer().query("rag.query", trace, state.get("original_query")) as run:
        final: dict[str, Any] = dict(app.invoke(state, config={"recursion_limit": 100}))
        final["usage"] = scope.usage.as_dict()
        run.finish(final)
    seconds = time.perf_counter() - t0
    observe_run(final, seconds)
    logger.info(
        "query finished",
        extra={"path": final.get("path"), "verdict": final.get("verdict"), "duration_ms": round(seconds * 1000),
               **{k: v for k, v in final["usage"].items() if k != "by_model"},
               "budget_note": final.get("budget_note") or None},
    )  # fmt: skip
    return final


# Fields from node updates that are safe and useful to show in a live timeline.
_STEP_FIELDS = ("path", "route_reason", "grader_decision", "loop_count", "verdict", "verifier_feedback",
                "budget_note", "agent_steps")  # fmt: skip


def step_event(node: str, update: dict[str, Any], prev_tools: int) -> dict[str, Any]:
    ev: dict[str, Any] = {"node": node, **{k: update[k] for k in _STEP_FIELDS if update.get(k) not in (None, "")}}
    log = update.get("tool_log")
    if log and len(log) > prev_tools:
        ev["tools"] = [{"tool": e["tool"], "args": e["args"], "n_results": e["n_results"]} for e in log[prev_tools:]]
    return ev


def stream_query(
    app: Any, state: dict[str, Any], config: Settings, emit: Callable[[str, dict[str, Any]], None],
    cancelled: Callable[[], bool] = lambda: False, trace: TraceInfo | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Like ``run_query`` but emits ('step'|'token'|'reset', data) events while running."""
    t0 = time.perf_counter()
    final: dict[str, Any] = dict(state)
    n_tools = 0
    with usage.run_scope(config) as scope, observer().query("rag.query", trace, state.get("original_query")) as run:
        for mode, chunk in app.stream(state, config={"recursion_limit": 100}, stream_mode=["updates", "custom"]):
            if cancelled():
                logger.info("client disconnected; stopping run")
                break
            if mode == "custom":
                if chunk.get("type") == "token":
                    emit("token", {"text": chunk["text"]})
                elif chunk.get("type") == "draft_start" and chunk.get("attempt", 1) > 1:
                    emit("reset", {"attempt": chunk["attempt"]})
                continue
            for node, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                final.update(update)  # every field is last-write-wins
                emit("step", step_event(node, update, n_tools))
                n_tools = len(final.get("tool_log") or [])
        final["usage"] = scope.usage.as_dict()
        run.finish(final)
    observe_run(final, time.perf_counter() - t0)
    return final

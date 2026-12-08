"""
Graph state. Nodes return partial dicts; every field is last-write-wins.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from legal_rag.retrieval.search import RetrievedChunk

Path = Literal["fast", "agent", "refused", ""]
Verdict = Literal["supported", "no_answer", "unsupported", "no_citations", "bad_citations", "unverified", ""]


class Citation(TypedDict):
    n: int
    chunk_id: str
    source: str
    chunk_index: int | str
    snippet: str


class AgenticRAGState(TypedDict, total=False):
    # ── input ─────────────────────────────────────────────────────────────
    original_query: str
    current_query: str  # memory-resolved / rewritten form used for retrieval
    template_name: str
    top_k: int
    retrieval_mode: Literal["auto", "precise", "hybrid", "hybrid_rerank"]
    hybrid_alpha: float
    force_rerank: bool
    memory_context: str
    chat_history: str  # recent turns of this session, for rewriting follow-up questions
    session_id: str
    profile_id: str

    # ── routing ───────────────────────────────────────────────────────────
    # The input rails (guardrails/rails.py): passed; blocked; error = they could not run (fails closed).
    guard_verdict: Literal["passed", "blocked", "error", ""]
    guard_rail: str  # the NeMo flow that blocked, e.g. "self check input"
    answer_style: Literal["normal", "one_word", "one_sentence", "short", "brief_reasoning", "structured"]
    path: Path
    route_reason: str

    # ── fast path ─────────────────────────────────────────────────────────
    grader_decision: Literal["YES", "NO", ""]
    loop_count: int

    # ── agent path ────────────────────────────────────────────────────────
    agent_messages: list[dict[str, Any]]
    agent_steps: int
    agent_done: bool
    evidence_ids: list[str]  # chunk ids the agent selected via finish()
    tool_log: list[dict[str, Any]]  # [{step, tool, args, n_results}] for UI/tracing
    web_search_count: int

    # ── evidence & answer ─────────────────────────────────────────────────
    retrieved_chunks: list[RetrievedChunk]  # everything retrieved this run (agent short ids index into it)
    evidence: list[RetrievedChunk]  # the chunks the answer was written from; [n] cites evidence[n-1]
    draft: str  # answer before post-processing
    generation: str  # final answer shown to the user
    citations: list[Citation]
    verdict: Verdict
    verify_attempts: int
    verifier_feedback: str

    # ── bookkeeping ───────────────────────────────────────────────────────
    error: str  # last LLM/tool failure ("" when none); nodes never raise
    budget_note: str  # set when a budget stopped the run early
    llm_provider: str


def build_initial_state(
    query: str,
    *,
    resolved_query: str | None = None,
    template_name: str = "default_qa",
    top_k: int | None = None,
    hybrid: bool = False,
    rerank: bool = False,
    memory_context: str = "",
    chat_history: str = "",
    session_id: str = "",
    profile_id: str = "",
) -> dict[str, Any]:
    """The single place that builds the graph input, shared by CLI, API and evals."""
    state: dict[str, Any] = {
        "original_query": query,
        "current_query": resolved_query or query,
        "template_name": template_name,
        "retrieval_mode": "hybrid" if hybrid else "auto",
        "force_rerank": bool(rerank),
        "memory_context": memory_context,
        "chat_history": chat_history,
        "session_id": session_id,
        "profile_id": profile_id,
        "guard_verdict": "",
        "guard_rail": "",
        "path": "",
        "route_reason": "",
        "grader_decision": "",
        "loop_count": 0,
        "agent_messages": [],
        "agent_steps": 0,
        "agent_done": False,
        "evidence_ids": [],
        "tool_log": [],
        "web_search_count": 0,
        "retrieved_chunks": [],
        "evidence": [],
        "draft": "",
        "generation": "",
        "citations": [],
        "verdict": "",
        "verify_attempts": 0,
        "verifier_feedback": "",
        "error": "",
        "budget_note": "",
        "llm_provider": "",
    }
    if top_k:
        state["top_k"] = int(top_k)
    return state

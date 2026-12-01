# agent/state.py
# Shared state TypedDict that flows through every node in the graph.

from __future__ import annotations

from typing import Any, Literal, TypedDict

from legal_rag.retrieval.search import RetrievedChunk


class AgenticRAGState(TypedDict, total=False):
    original_query: str
    current_query: str
    sub_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    generation: str

    loop_count: int
    web_search_count: int

    route_decision: Literal["PRECISE", "SIMPLE", "COMPLEX", "AMBIGUOUS", ""]
    grader_decision: Literal["YES", "NO", ""]
    domain_check: Literal["LEGAL", "OFF_TOPIC", ""]

    template_name: str
    answer_style: Literal[
        "normal",
        "one_word",
        "one_sentence",
        "short",
        "brief_reasoning",
        "structured",
    ]
    retrieval_mode: Literal["auto", "precise", "hybrid", "hybrid_rerank"]
    top_k: int
    hybrid_alpha: float
    force_rerank: bool

    memory_context: str
    session_id: str
    profile_id: str

    # Last LLM/tool failure seen during the run ("" when none). Nodes never raise;
    # they record the failure here and fall back to a safe default.
    error: str
    # Which LLM backend produced the answer: "groq" | "local" | "mock".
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
    session_id: str = "",
    profile_id: str = "",
) -> dict[str, Any]:
    """The single place that builds the graph input - shared by CLI and web API."""
    state: dict[str, Any] = {
        "original_query": query,
        "current_query": resolved_query or query,
        "sub_queries": [],
        "retrieved_chunks": [],
        "generation": "",
        "loop_count": 0,
        "web_search_count": 0,
        "route_decision": "",
        "grader_decision": "",
        "domain_check": "",
        "template_name": template_name,
        "retrieval_mode": "hybrid" if hybrid else "auto",
        "force_rerank": bool(rerank),
        "memory_context": memory_context,
        "session_id": session_id,
        "profile_id": profile_id,
        "error": "",
        "llm_provider": "",
    }
    if top_k:
        state["top_k"] = int(top_k)
    return state

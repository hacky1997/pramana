# agent/state.py
# Shared state TypedDict that flows through every node in the graph.

from typing import List, Literal, TypedDict

from retrieve.retriever import RetrievedChunk


class AgenticRAGState(TypedDict, total=False):
    original_query: str
    current_query: str
    sub_queries: List[str]
    retrieved_chunks: List[RetrievedChunk]
    generation: str

    loop_count: int
    web_search_count: int

    route_decision: Literal["PRECISE", "SIMPLE", "COMPLEX", "AMBIGUOUS"]
    grader_decision: Literal["YES", "NO"]
    domain_check: Literal["LEGAL", "OFF_TOPIC"]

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
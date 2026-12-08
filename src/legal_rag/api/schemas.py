"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from legal_rag.settings import HostedProvider, get_settings

_S = get_settings()

TemplateName = Literal["default_qa", "chain_of_thought_legal", "summarize_statute", "compare_clauses"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=_S.max_query_chars)
    top_k: int | None = Field(default=None, ge=1, le=_S.max_top_k)
    template_name: TemplateName = "default_qa"
    hybrid: bool = False
    rerank: bool = False
    # Answer with this provider alone (no fallback); None: the configured provider and fallbacks.
    llm_provider: HostedProvider | None = None
    # Opaque id returned by a previous response; enables follow-up questions.
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{16,64}$")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        return v


class CitationOut(BaseModel):
    n: int
    chunk_id: str
    source: str
    chunk_index: int | str
    snippet: str


class ModelUsageOut(BaseModel):
    calls: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int


class UsageOut(BaseModel):
    llm_calls: int = 0
    failed_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0  # part of completion_tokens, when the provider reports it
    estimated: bool = False  # some counts estimated: the provider reported no usage for a call
    by_model: dict[str, ModelUsageOut] = Field(default_factory=dict)  # "provider:model" -> usage


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    path: str
    route_reason: str
    verdict: str
    tool_calls: list[dict[str, Any]]
    latency: float
    usage: UsageOut
    web_searches: int
    llm_provider: str
    budget_note: str | None
    error: str | None
    request_id: str
    session_id: str


class ChunkOut(BaseModel):
    chunk_id: str
    source: str
    chunk_index: int | str
    text: str

"""
Guard, policy, routing and the fast retrieval path.

Contract: every node returns a partial dict and never raises. LLM / tool
failures are written to state["error"] and the node falls back to a safe
default, so the graph always reaches END.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from legal_rag.agent.common import LLMCaller, parse_yes_no
from legal_rag.agent.router import planner_route, rule_route
from legal_rag.agent.state import AgenticRAGState
from legal_rag.guardrails.rails import InputGuard
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.retriever import Retriever
from legal_rag.retrieval.search import RetrievedChunk, hybrid_retrieve, rerank_bm25, retrieve
from legal_rag.settings import Settings

logger = get_logger(__name__)

Node = Callable[[AgenticRAGState], dict[str, Any]]

SHORT_STYLES = {"one_word", "one_sentence", "short"}

REFUSAL_MSG = (
    "I can't help with that. I answer questions about the law, legal rights, contracts and court "
    "procedure; please ask one of those."
)
GUARD_UNAVAILABLE_MSG = (
    "The safety check could not run because the language model is unavailable, so I couldn't answer. "
    "Please try again later."
)

# ─────────────────────────── query understanding ─────────────────────────────

_ONE_WORD_RE = re.compile(r"\b(one|single)[- ]word\b", re.I)
_ONE_SENTENCE_RE = re.compile(r"\b(one|single)[- ]sentence\b", re.I)
_REF_KIND = r"(?:ipc\s+)?(?:section|article|clause|rule)"
# Only an explicit request for a provision *number* makes a query a precise
# lookup. Plain topic words ("contract", "act", "rule of law") must not.
_NUMBER_ASK_RE = re.compile(
    rf"\b(?:which|what)\s+{_REF_KIND}\b"
    rf"|\b{_REF_KIND}\s+(?:number|no\.?)\b"
    rf"|\b(?:only|just)\s+(?:the\s+)?{_REF_KIND}\b"
    rf"|\bunder\s+which\s+(?:{_REF_KIND}|provision)\b",
    re.I,
)


def _looks_like_precise_lookup(query: str) -> bool:
    return bool(_NUMBER_ASK_RE.search(query))


def _infer_answer_style(query: str, template_name: str) -> str:
    if _ONE_WORD_RE.search(query):
        return "one_word"
    if _ONE_SENTENCE_RE.search(query):
        return "one_sentence"
    if _looks_like_precise_lookup(query):
        return "short"
    if template_name == "chain_of_thought_legal":
        return "brief_reasoning"
    if template_name in {"summarize_statute", "compare_clauses"}:
        return "structured"
    return "normal"


def _infer_retrieval_mode(template_name: str, answer_style: str) -> str:
    if answer_style in SHORT_STYLES:
        return "precise"
    if template_name in {"summarize_statute", "compare_clauses"}:
        return "hybrid_rerank"
    return "hybrid"


def _infer_top_k(template_name: str, answer_style: str, default: int) -> int:
    if answer_style in SHORT_STYLES:
        return 3
    if template_name == "compare_clauses":
        return 6
    return default


# ─────────────────────────── output parsing ──────────────────────────────────


def _asked_reference_kind(question: str) -> str | None:
    q = question.lower()
    if re.search(r"\bipc\b", q) and re.search(r"\bsection\b", q):
        return "IPC Section"
    for kind in ("section", "article", "clause", "rule"):
        if re.search(rf"\b{kind}\b", q):
            return kind.capitalize()
    return None


def _first_sentence(text: str) -> str:
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return re.split(r"(?<=[.!?])\s+", first_line)[0].strip()


def _normalise_short_answer(answer: str, question: str, style: str) -> str:
    """Shorten answers for one-word / one-sentence / provision-number requests.

    A provision number is only extracted when the question asked for one, and
    only from a matching "Section/Article/... N" pattern, never from any digit.
    """
    a = answer.strip()
    if not a or a.lower().startswith("not found"):
        return a

    kind = _asked_reference_kind(question) if style in {"short", "one_word"} else None
    if kind:
        word = "section" if kind == "IPC Section" else kind.lower()
        # The whole number: dotted (4.2.1), suffixed (120-B) and sub-clauses (13(1)(ia)), not "4".
        m = re.search(rf"\b{word}\s*(\d+(?:\.\d+)*(?:-?[A-Za-z]{{1,2}})?(?:\([0-9a-z]{{1,4}}\))*)", a, flags=re.I)
        if m:
            return f"{kind} {m.group(1)}"

    sentence = _first_sentence(a)
    if style == "one_word":
        words = sentence.split()
        return words[0].strip(" .,:;") if words else sentence
    return sentence


def _postprocess_answer(answer: str, question: str, answer_style: str) -> str:
    style = (answer_style or "normal").lower().strip()
    if style in SHORT_STYLES:
        return _normalise_short_answer(answer, question, style)
    if style == "brief_reasoning":
        lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
        if len(lines) > 6:
            return "\n".join(lines[:6])
    return answer.strip()


# ─────────────────────────── nodes ───────────────────────────────────────────


def _first_line(text: str | None) -> str:
    """The first non-empty line, without wrapping quotes or a 'Standalone question:' label."""
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:standalone question|question)\s*:\s*", "", line, flags=re.I).strip().strip("\"'")
        if line:
            return line
    return ""


def _err(err: str | None) -> dict[str, Any]:
    return {"error": err} if err else {}


def make_fast_nodes(config: Settings, retriever: Retriever, llm: LLMCaller) -> dict[str, Node]:
    top_n = config.generator_top_n
    collection, embedder = retriever.collection, retriever.embedder
    input_guard = InputGuard(config.control_max_tokens, config.control_query_chars)

    def contextualize(state: AgenticRAGState) -> dict[str, Any]:
        """Rewrite a follow-up into a standalone question for retrieval (the usual
        "condense question" step). Only runs when the session has history; on failure the
        memory heuristic's form of the query stands."""
        history = (state.get("chat_history") or "").strip()
        if not history or not config.memory_condense_query:
            return {}
        r = llm("contextualizer", "agent_contextualizer", state["original_query"], history,
                max_tokens=config.rewrite_max_tokens, reserve=3)  # fmt: skip
        standalone = _first_line(r.text)
        if not standalone:
            return _err(r.error)
        return {"current_query": standalone, **_err(r.error)}

    def guard(state: AgenticRAGState) -> dict[str, Any]:
        # What the user typed, with the conversation before it: the rewritten standalone form can
        # lose the topic of a follow-up ("then what is the clause of that?").
        v = input_guard.check(state["original_query"], state.get("chat_history") or "")
        out: dict[str, Any] = {"guard_verdict": v.status, "guard_rail": v.rail or ""}
        return {**out, **_err(f"guard: {v.detail}" if v.detail else None)}

    def refuse(state: AgenticRAGState) -> dict[str, Any]:
        if state.get("guard_verdict") == "error":  # fails closed: no answer without the input check
            return {"path": "refused", "generation": GUARD_UNAVAILABLE_MSG, "verdict": "unverified"}
        return {"path": "refused", "generation": REFUSAL_MSG, "verdict": "no_answer"}

    def policy(state: AgenticRAGState) -> dict[str, Any]:
        template = state.get("template_name") or "default_qa"
        style = _infer_answer_style(state["original_query"], template)
        mode: str | None = state.get("retrieval_mode")
        if not mode or mode == "auto":
            mode = _infer_retrieval_mode(template, style)
        alpha = float(state.get("hybrid_alpha") or (0.8 if mode == "precise" else config.hybrid_alpha))
        return {
            "template_name": template,
            "answer_style": style,
            "retrieval_mode": mode,
            "top_k": int(state.get("top_k") or _infer_top_k(template, style, config.top_k)),
            "hybrid_alpha": alpha,
            "force_rerank": bool(state.get("force_rerank")) or mode == "hybrid_rerank",
        }

    def route(state: AgenticRAGState) -> dict[str, Any]:
        path, reason = rule_route(
            state["original_query"], state.get("template_name", ""), state.get("answer_style", "")
        )
        if path is not None:
            return {"path": path, "route_reason": reason}
        r = llm("planner", "agent_planner", state["current_query"], max_tokens=config.control_max_tokens)
        path, reason = planner_route(r.text)
        return {"path": path, "route_reason": reason, **_err(r.error)}

    def fast_retrieve(state: AgenticRAGState) -> dict[str, Any]:
        q = state["current_query"]
        top_k = int(state.get("top_k") or config.top_k)
        alpha = float(state.get("hybrid_alpha", config.hybrid_alpha))
        try:
            if config.retriever == "scoped":
                chunks = retriever.search(q, max(top_k, top_n))
            elif state.get("retrieval_mode") == "precise":
                cands = retrieve(q, collection, embedder, top_k=config.candidate_pool(top_k))
                chunks = rerank_bm25(q, cands, top_k=top_k, alpha=alpha, exact_boost=config.exact_ref_boost)
            else:
                k = max(top_k, top_n)
                chunks = hybrid_retrieve(
                    q, collection, embedder, top_k=k, alpha=alpha,
                    exact_boost=config.exact_ref_boost, candidates=config.candidate_pool(k),
                )  # fmt: skip
        except (RuntimeError, ValueError, KeyError) as exc:
            msg = f"retriever: {type(exc).__name__}: {exc}"
            logger.error("Retrieval failed: %s", msg)
            return {"retrieved_chunks": [], "error": msg}
        merged: dict[str, RetrievedChunk] = {c.id: c for c in state.get("retrieved_chunks", [])}
        for c in chunks:
            if c.id not in merged or c.score > merged[c.id].score:
                merged[c.id] = c
        return {"retrieved_chunks": sorted(merged.values(), key=lambda c: c.score, reverse=True)}

    def grade(state: AgenticRAGState) -> dict[str, Any]:
        from legal_rag.agent.common import numbered_context

        chunks = state.get("retrieved_chunks", [])[:top_n]
        if not chunks:
            return {"grader_decision": "NO"}
        # Keep room for answer + verify; if the budget is short, grade optimistically.
        r = llm(
            "grader", "agent_grader", state["original_query"], numbered_context(chunks),
            max_tokens=config.control_max_tokens, reserve=2,
        )  # fmt: skip
        return {"grader_decision": parse_yes_no(r.text) if r.text is not None else "YES", **_err(r.error)}

    def rewrite(state: AgenticRAGState) -> dict[str, Any]:
        r = llm("rewriter", "agent_rewriter", state["current_query"], max_tokens=config.rewrite_max_tokens, reserve=2)
        lines = [ln.strip().strip('"') for ln in (r.text or "").splitlines() if ln.strip()]
        return {
            "current_query": lines[0] if lines else state["current_query"],
            "loop_count": int(state.get("loop_count", 0)) + 1,
            **_err(r.error),
        }

    return {
        "contextualize": contextualize,
        "guard": guard,
        "refuse": refuse,
        "policy": policy,
        "route": route,
        "fast_retrieve": fast_retrieve,
        "grade": grade,
        "rewrite": rewrite,
    }

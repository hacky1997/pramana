# agent/nodes.py
# All node functions for the Agentic RAG graph.
#
# Contract: every node returns a partial dict and never raises. LLM / tool
# failures are written to state["error"] and the node falls back to a safe
# default, so the graph always reaches END.

from __future__ import annotations

import re
from typing import Any

from legal_rag.agent.state import AgenticRAGState
from legal_rag.llm.prompts import Templates, build_messages, generate_answer
from legal_rag.llm.providers import LLMError, get_provider
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.search import (
    RetrievedChunk,
    format_context,
    hybrid_retrieve,
    rerank_bm25,
    retrieve,
    score_chunks,
)
from legal_rag.settings import Settings
from legal_rag.web.search import web_search

logger = get_logger(__name__)

SHORT_STYLES = {"one_word", "one_sentence", "short"}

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


def _parse_yes_no(text: str) -> str:
    """Read the verdict from the *start* of the reply; anything else is NO."""
    m = re.match(r"\W*(yes|no)\b", text or "", flags=re.I)
    return m.group(1).upper() if m else "NO"


def _parse_domain(text: str) -> str:
    t = (text or "").upper()
    if re.search(r"\bOFF[_\s-]?TOPIC\b", t):
        return "OFF_TOPIC"
    # DECISION: unparseable verdicts default to LEGAL - wrongly refusing a legal
    # question is worse than running retrieval on an off-topic one.
    return "LEGAL"


def _parse_route(text: str) -> str:
    t = (text or "").upper()
    for route in ("PRECISE", "COMPLEX", "AMBIGUOUS", "SIMPLE"):
        if re.search(rf"\b{route}\b", t):
            return route
    return "SIMPLE"


def _clean_lines(text: str) -> list[str]:
    """Split a list-style LLM reply into lines, stripping numbering/bullets/quotes."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if line:
            out.append(line)
    return out


def _filter_expanded_queries(original: str, candidates: list[str]) -> list[str]:
    """Keep only expansions that preserve enough of the original intent."""

    def toks(text: str) -> set[str]:
        return set(re.findall(r"[A-Za-z0-9]+", text.lower()))

    orig = toks(original)
    keep: list[str] = []
    for cand in candidates:
        ct = toks(cand)
        if ct and len(orig & ct) / max(len(orig), 1) >= 0.35:
            keep.append(cand)
    return keep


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
    only from a matching "Section/Article/... N" pattern - never from any digit.
    """
    a = answer.strip()
    if not a or a.lower().startswith("not found"):
        return a

    kind = _asked_reference_kind(question) if style in {"short", "one_word"} else None
    if kind:
        word = "section" if kind == "IPC Section" else kind.lower()
        m = re.search(rf"\b{word}\s*(\d{{1,4}}[A-Za-z]?)\b", a, flags=re.I)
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


# ─────────────────────────── node factory ────────────────────────────────────


def make_nodes(config: Settings, collection, embed_model, embed_tokenizer, templates: Templates):
    max_tokens = int(config.max_new_tokens)
    temperature = float(config.temperature)
    max_ctx = int(config.max_context_chars)
    generator_top_n = int(config.generator_top_n)
    default_top_k = int(config.top_k)
    default_alpha = float(config.hybrid_alpha)
    exact_boost = float(config.exact_ref_boost)

    def _call_llm(
        node: str, question: str, context: str, template_name: str, tokens: int = 64
    ) -> tuple[str | None, str | None]:
        """Return (text, None) on success or (None, error_message) on failure."""
        try:
            messages = build_messages(question, context, template_name, templates, max_ctx)
            text = generate_answer(messages, max_tokens=tokens, temperature=temperature, task=template_name)
            return text, None
        except (LLMError, KeyError, ValueError) as exc:
            msg = f"{node}: {type(exc).__name__}: {exc}"
            logger.error("LLM call failed in %s", msg)
            return None, msg

    def _err(err: str | None) -> dict[str, Any]:
        return {"error": err} if err else {}

    def domain_checker_node(state: AgenticRAGState):
        logger.info("--- NODE: DOMAIN CHECKER ---")
        text, err = _call_llm("domain_checker", state["original_query"], "", "agent_domain_checker", 8)
        return {"domain_check": _parse_domain(text or ""), **_err(err)}

    def policy_node(state: AgenticRAGState):
        logger.info("--- NODE: POLICY ---")
        template_name = state.get("template_name") or "default_qa"
        answer_style = _infer_answer_style(state["original_query"], template_name)

        retrieval_mode: str | None = state.get("retrieval_mode")
        if not retrieval_mode or retrieval_mode == "auto":
            retrieval_mode = _infer_retrieval_mode(template_name, answer_style)

        top_k = int(state.get("top_k") or _infer_top_k(template_name, answer_style, default_top_k))
        hybrid_alpha = float(state.get("hybrid_alpha") or (0.8 if retrieval_mode == "precise" else default_alpha))
        return {
            "template_name": template_name,
            "answer_style": answer_style,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "hybrid_alpha": hybrid_alpha,
            "force_rerank": bool(state.get("force_rerank", False)) or retrieval_mode == "hybrid_rerank",
        }

    def planner_node(state: AgenticRAGState):
        logger.info("--- NODE: PLANNER ---")
        if state.get("answer_style") in SHORT_STYLES:
            return {"route_decision": "PRECISE"}
        text, err = _call_llm("planner", state["current_query"], "", "agent_planner", 8)
        return {"route_decision": _parse_route(text or ""), **_err(err)}

    def decomposer_node(state: AgenticRAGState):
        logger.info("--- NODE: DECOMPOSER ---")
        text, err = _call_llm("decomposer", state["current_query"], "", "agent_decomposer", 200)
        subs = _clean_lines(text or "")[:3]
        queries = list(dict.fromkeys([state["current_query"], *subs]))
        return {"sub_queries": queries, **_err(err)}

    def expander_node(state: AgenticRAGState):
        logger.info("--- NODE: QUERY EXPANDER ---")
        text, err = _call_llm("expander", state["current_query"], "", "agent_expander_v2", 200)
        expanded = _filter_expanded_queries(state["current_query"], _clean_lines(text or ""))[:3]
        queries = list(dict.fromkeys([state["current_query"], *expanded]))
        return {"sub_queries": queries, **_err(err)}

    def retriever_node(state: AgenticRAGState):
        logger.info("--- NODE: RETRIEVER ---")
        raw = state.get("sub_queries") or [state["current_query"]]
        queries = [q for q in raw if q.strip()] or [state["original_query"]]

        top_k = int(state.get("top_k") or default_top_k)
        mode = state.get("retrieval_mode", "hybrid")
        alpha = float(state.get("hybrid_alpha", default_alpha))

        best: dict[str, RetrievedChunk] = {}
        try:
            for q in queries:
                if mode == "precise":
                    candidates = retrieve(
                        q, collection, embed_model, embed_tokenizer, config.device, top_k=max(top_k * 4, 12)
                    )
                    chunks = rerank_bm25(q, candidates, top_k=top_k, alpha=alpha, exact_boost=exact_boost)
                else:
                    chunks = hybrid_retrieve(
                        q,
                        collection,
                        embed_model,
                        embed_tokenizer,
                        config.device,
                        top_k=top_k,
                        alpha=alpha,
                        exact_boost=exact_boost,
                    )
                # Dedup by the real Chroma id; keep each chunk's best score.
                for c in chunks:
                    if c.id not in best or c.score > best[c.id].score:
                        best[c.id] = c
        except (RuntimeError, ValueError, KeyError) as exc:
            msg = f"retriever: {type(exc).__name__}: {exc}"
            logger.error("Retrieval failed - %s", msg)
            return {"retrieved_chunks": list(best.values()), "error": msg}

        all_chunks = sorted(best.values(), key=lambda x: x.score, reverse=True)
        if state.get("force_rerank") and all_chunks:
            all_chunks = rerank_bm25(
                state["current_query"],
                all_chunks,
                top_k=max(top_k, generator_top_n),
                alpha=alpha,
                exact_boost=exact_boost,
            )
        return {"retrieved_chunks": all_chunks}

    def grader_node(state: AgenticRAGState):
        logger.info("--- NODE: GRADER ---")
        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return {"grader_decision": "NO"}
        context = format_context(chunks[:generator_top_n])
        text, err = _call_llm("grader", state["original_query"], context, "agent_grader", 4)
        return {"grader_decision": _parse_yes_no(text or ""), **_err(err)}

    def web_grader_node(state: AgenticRAGState):
        logger.info("--- NODE: WEB GRADER ---")
        chunks = state.get("retrieved_chunks", [])
        web_chunks = [c for c in chunks if c.metadata.get("source_type") == "web"]
        if not web_chunks:
            return {"grader_decision": "NO"}
        text, err = _call_llm("web_grader", state["original_query"], format_context(web_chunks), "web_grader", 4)
        decision = _parse_yes_no(text or "")
        update: dict[str, Any] = {"grader_decision": decision, **_err(err)}
        if decision == "NO":
            # Irrelevant web content must not reach the generator.
            update["retrieved_chunks"] = [c for c in chunks if c.metadata.get("source_type") != "web"]
        return update

    def rewriter_node(state: AgenticRAGState):
        logger.info("--- NODE: REWRITER ---")
        text, err = _call_llm("rewriter", state["current_query"], "", "agent_rewriter", 128)
        lines = _clean_lines(text or "")
        new_query = lines[0] if lines else state["current_query"]
        return {
            "current_query": new_query,
            "loop_count": int(state.get("loop_count", 0)) + 1,
            "sub_queries": [],
            **_err(err),
        }

    def web_search_node(state: AgenticRAGState):
        logger.info("--- NODE: WEB SEARCH ---")
        web_chunks, err = web_search(state["current_query"], config)
        if web_chunks:
            try:
                web_chunks = score_chunks(
                    state["original_query"],
                    web_chunks,
                    embed_model,
                    embed_tokenizer,
                    config.device,
                    alpha=default_alpha,
                    exact_boost=exact_boost,
                )
            except (RuntimeError, ValueError) as exc:
                logger.error("Scoring web chunks failed: %s", exc)
                err = err or f"web_search: {type(exc).__name__}: {exc}"
        return {
            "retrieved_chunks": list(state.get("retrieved_chunks", [])) + web_chunks,
            "web_search_count": int(state.get("web_search_count", 0)) + 1,
            **_err(err),
        }

    def generator_node(state: AgenticRAGState):
        logger.info("--- NODE: GENERATOR ---")
        provider_name = get_provider(config).name

        if state.get("domain_check") == "OFF_TOPIC":
            return {
                "generation": (
                    "I'm sorry, but your question does not appear to be related "
                    "to the legal domain. Please ask a legal question."
                ),
                "llm_provider": provider_name,
            }

        best_chunks = sorted(state.get("retrieved_chunks", []), key=lambda x: x.score, reverse=True)
        best_chunks = best_chunks[:generator_top_n]
        retrieved_context = format_context(best_chunks)
        memory_context = (state.get("memory_context") or "").strip()
        context = (
            f"{memory_context}\n\n[Retrieved Context]\n{retrieved_context}" if memory_context else retrieved_context
        )

        template_name = state.get("template_name") or "default_qa"
        text, err = _call_llm("generator", state["original_query"], context, template_name, max_tokens)
        if text is None:
            return {
                "generation": "Sorry - the language model failed to produce an answer. Please try again.",
                "retrieved_chunks": best_chunks,
                "llm_provider": provider_name,
                **_err(err),
            }
        answer = _postprocess_answer(text, state["original_query"], state.get("answer_style") or "normal")
        # Report exactly the chunks the answer was grounded on.
        return {"generation": answer, "retrieved_chunks": best_chunks, "llm_provider": provider_name}

    return {
        "domain_checker_node": domain_checker_node,
        "policy_node": policy_node,
        "planner_node": planner_node,
        "decomposer_node": decomposer_node,
        "expander_node": expander_node,
        "retriever_node": retriever_node,
        "grader_node": grader_node,
        "web_grader_node": web_grader_node,
        "rewriter_node": rewriter_node,
        "web_search_node": web_search_node,
        "generator_node": generator_node,
    }

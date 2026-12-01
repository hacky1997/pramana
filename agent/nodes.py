# agent/nodes.py
# All node functions for the Agentic RAG graph.

from __future__ import annotations

import os
import re
import uuid
from typing import List

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

import utils
from agent.state import AgenticRAGState
from generate.generator import build_messages, generate_answer
from ingest.generate_embeddings import embed_texts
from retrieve.retriever import (
    RetrievedChunk,
    format_context,
    hybrid_retrieve,
    retrieve,
    rerank_bm25,
)

logger = utils.get_logger(__name__)


_SHORT_ANSWER_HINTS = (
    "only",
    "just",
    "one word",
    "one-word",
    "single word",
    "one sentence",
    "single sentence",
    "brief answer",
    "give me only",
    "answer in one",
    "return only",
    "tell me only",
    "ipc section",
    "section only",
)

_SECTION_LOOKUP_HINTS = (
    "section",
    "ipc",
    "article",
    "clause",
    "rule",
    "order",
    "act",
)


def _looks_like_precise_lookup(query: str) -> bool:
    q = query.lower()
    return any(h in q for h in _SHORT_ANSWER_HINTS) or (
        any(h in q for h in _SECTION_LOOKUP_HINTS)
        and any(tok in q for tok in ("what", "which", "section", "provision", "penalty", "charge"))
    )


def _infer_answer_style(query: str, template_name: str) -> str:
    q = query.lower().strip()

    if any(h in q for h in ("one word", "one-word", "single word")):
        return "one_word"
    if any(h in q for h in ("one sentence", "single sentence")):
        return "one_sentence"
    if _looks_like_precise_lookup(q):
        return "short"
    if template_name == "chain_of_thought_legal":
        return "brief_reasoning"
    if template_name in {"summarize_statute", "compare_clauses"}:
        return "structured"
    return "normal"


def _infer_retrieval_mode(query: str, template_name: str, answer_style: str) -> str:
    if answer_style in {"one_word", "one_sentence", "short"}:
        return "precise"
    if template_name in {"summarize_statute", "compare_clauses"}:
        return "hybrid_rerank"
    return "hybrid"


def _infer_top_k(query: str, template_name: str, answer_style: str) -> int:
    if answer_style in {"one_word", "one_sentence", "short"}:
        return 3
    if template_name == "compare_clauses":
        return 6
    if template_name == "chain_of_thought_legal":
        return 5
    return 5


def _call_llm(question: str, context: str, template_name: str, templates: dict, model: str) -> str:
    messages = build_messages(question, context, template_name, templates)
    return generate_answer(messages, model=model, temperature=0.0, max_tokens=512)


def _extract_citations(text: str):
    """
    Pull legal citations/section-like references out of context.
    """
    patterns = [
        r"Section\s+\d+[A-Za-z]?",
        r"IPC\s+Section\s+\d+[A-Za-z]?",
        r"Article\s+\d+[A-Za-z]?",
        r"AIR\s+\d{4}\s+[A-Z]+\s+\d+",
        r"\(\d{4}\)\s+\d+\s+SCC\s+\d+",
    ]

    citations = []
    for pat in patterns:
        citations.extend(re.findall(pat, text, flags=re.IGNORECASE))

    return list(dict.fromkeys(citations))


def _normalise_short_answer(answer: str, question: str) -> str:
    """
    Force short answers to remain short and section-like when appropriate.
    """
    q = question.lower()
    a = answer.strip()

    patterns = [
        r"\bIPC\s*Section\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bSection\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bArticle\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bClause\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bRule\s*(\d{1,4}[A-Za-z]?)\b",
        r"\b(\d{1,4}[A-Za-z]?)\b",
    ]

    for pat in patterns:
        m = re.search(pat, a, flags=re.IGNORECASE)
        if m:
            token = m.group(1) if m.lastindex else m.group(0)
            token = token.strip()
            if "ipc" in q:
                return f"IPC Section {token}"
            if "section" in q:
                return f"Section {token}"
            if "article" in q:
                return f"Article {token}"
            if "clause" in q:
                return f"Clause {token}"
            return token

    first_line = a.splitlines()[0].strip() if a else ""
    if not first_line:
        return ""
    first_sentence = re.split(r"(?<=[.!?])\s+", first_line)[0].strip()
    words = first_sentence.split()
    return " ".join(words[: min(10, len(words))]).strip(" :-;,")


def _postprocess_answer(answer: str, question: str, answer_style: str) -> str:
    style = (answer_style or "normal").lower().strip()
    if style in {"one_word", "one_sentence", "short"}:
        return _normalise_short_answer(answer, question)
    if style in {"brief_reasoning"}:
        lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
        if len(lines) > 6:
            return "\n".join(lines[:6]).strip()
    return answer.strip()


def _filter_expanded_queries(original: str, candidates: List[str]) -> List[str]:
    """
    Keep only expansions that preserve enough of the original intent.
    """
    def toks(text: str) -> set[str]:
        return set(re.findall(r"[A-Za-z0-9]+", text.lower()))

    orig = toks(original)
    keep: List[str] = []
    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        ct = toks(c)
        if not ct:
            continue
        overlap = len(orig & ct) / max(len(orig), 1)
        if overlap >= 0.35:
            keep.append(c)
    return keep


def make_nodes(config: dict, collection, embed_model, embed_tokenizer, templates: dict):
    model_name = os.getenv("GENAI_MODEL", "azure_ai/genailab-maas-DeepSeek-V3-0324")

    def domain_checker_node(state: AgenticRAGState):
        logger.info("--- NODE: DOMAIN CHECKER ---")
        decision = _call_llm(
            question=state["original_query"],
            context="",
            template_name="agent_domain_checker",
            templates=templates,
            model=model_name,
        )
        decision = decision.strip().upper()
        decision = "LEGAL" if "LEGAL" in decision else "OFF_TOPIC"
        return {"domain_check": decision}

    def policy_node(state: AgenticRAGState):
        logger.info("--- NODE: POLICY ---")
        template_name = state.get("template_name") or "default_qa"
        answer_style = _infer_answer_style(state["current_query"], template_name)

        retrieval_mode = state.get("retrieval_mode")
        if not retrieval_mode or retrieval_mode == "auto":
            retrieval_mode = _infer_retrieval_mode(
                state["current_query"], template_name, answer_style
            )

        top_k = int(state.get("top_k") or _infer_top_k(state["current_query"], template_name, answer_style))
        hybrid_alpha = float(state.get("hybrid_alpha") or (0.8 if retrieval_mode == "precise" else 0.6))
        force_rerank = bool(state.get("force_rerank", False))

        return {
            "template_name": template_name,
            "answer_style": answer_style,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "hybrid_alpha": hybrid_alpha,
            "force_rerank": force_rerank,
        }

    def planner_node(state: AgenticRAGState):
        logger.info("--- NODE: PLANNER ---")

        if state.get("answer_style") in {"one_word", "one_sentence", "short"}:
            return {"route_decision": "PRECISE"}

        decision = _call_llm(
            question=state["current_query"],
            context="",
            template_name="agent_planner",
            templates=templates,
            model=model_name,
        ).strip().upper()

        if "PRECISE" in decision:
            route = "PRECISE"
        elif "COMPLEX" in decision:
            route = "COMPLEX"
        elif "AMBIGUOUS" in decision:
            route = "AMBIGUOUS"
        else:
            route = "SIMPLE"

        return {"route_decision": route}

    def decomposer_node(state: AgenticRAGState):
        logger.info("--- NODE: DECOMPOSER ---")
        result = _call_llm(
            question=state["current_query"],
            context="",
            template_name="agent_decomposer",
            templates=templates,
            model=model_name,
        )
        sub_queries = [q.strip() for q in result.split("\n") if q.strip()]
        return {"sub_queries": sub_queries}

    def expander_node(state: AgenticRAGState):
        logger.info("--- NODE: QUERY EXPANDER ---")
        result = _call_llm(
            question=state["current_query"],
            context="",
            template_name="agent_expander_v2",
            templates=templates,
            model=model_name,
        )
        expanded_queries = [q.strip() for q in result.split("\n") if q.strip()]
        expanded_queries = _filter_expanded_queries(state["current_query"], expanded_queries)
        queries_to_run = list(dict.fromkeys([state["current_query"]] + expanded_queries))
        return {"sub_queries": queries_to_run}

    def retriever_node(state: AgenticRAGState):
        logger.info("--- NODE: RETRIEVER ---")
        raw_queries = state.get("sub_queries") or [state["current_query"]]
        queries_to_run = [q for q in raw_queries if q.strip()] or [state["original_query"]]

        top_k = int(state.get("top_k") or 5)
        retrieval_mode = state.get("retrieval_mode", "hybrid")
        alpha = float(state.get("hybrid_alpha", 0.6))
        force_rerank = bool(state.get("force_rerank", False))

        all_chunks: List[RetrievedChunk] = []
        seen_ids = set()

        for q in queries_to_run:
            logger.debug("Retrieving for: %s", q)

            if retrieval_mode == "precise":
                candidates = retrieve(
                    query=q,
                    collection=collection,
                    embed_model=embed_model,
                    embed_tokenizer=embed_tokenizer,
                    device=config["DEVICE"],
                    top_k=min(max(top_k * 4, 12), collection.count()),
                )
                chunks = rerank_bm25(q, candidates, top_k=top_k)
            else:
                chunks = hybrid_retrieve(
                    query=q,
                    collection=collection,
                    embed_model=embed_model,
                    embed_tokenizer=embed_tokenizer,
                    device=config["DEVICE"],
                    top_k=top_k,
                    alpha=alpha,
                )

            for c in chunks:
                if c.id not in seen_ids:
                    seen_ids.add(c.id)
                    all_chunks.append(c)

        all_chunks.sort(key=lambda x: x.score, reverse=True)

        if force_rerank and all_chunks:
            all_chunks = rerank_bm25(state["current_query"], all_chunks, top_k=top_k)

        return {"retrieved_chunks": all_chunks}

    def grader_node(state: AgenticRAGState):
        logger.info("--- NODE: GRADER ---")
        context = format_context(state.get("retrieved_chunks", []))
        decision = _call_llm(
            question=state["original_query"],
            context=context,
            template_name="agent_grader",
            templates=templates,
            model=model_name,
        )
        decision = "YES" if "YES" in decision.upper() else "NO"
        return {"grader_decision": decision}

    def web_grader_node(state: AgenticRAGState):
        logger.info("--- NODE: WEB GRADER ---")
        context = format_context(state.get("retrieved_chunks", []))
        decision = _call_llm(
            question=state["original_query"],
            context=context,
            template_name="web_grader",
            templates=templates,
            model=model_name,
        )
        decision = "YES" if "YES" in decision.upper() else "NO"
        return {"grader_decision": decision}

    def rewriter_node(state: AgenticRAGState):
        logger.info("--- NODE: REWRITER ---")
        new_query = _call_llm(
            question=state["current_query"],
            context="",
            template_name="agent_rewriter",
            templates=templates,
            model=model_name,
        )
        if not new_query.strip() or new_query.startswith("ERROR_FALLBACK"):
            logger.warning("Rewriter returned empty. Keeping previous query.")
            new_query = state["current_query"]
        return {
            "current_query": new_query.strip(),
            "loop_count": int(state.get("loop_count", 0)) + 1,
            "sub_queries": [],
        }

    def web_search_node(state: AgenticRAGState):
        logger.info("--- NODE: WEB SEARCH ---")
        query = state["current_query"]
        web_chunks: List[RetrievedChunk] = []

        num_urls = config.get("WEB_SEARCH_NUM_RESULTS", 5)
        timeout = config.get("WEB_SEARCH_TIMEOUT", 8)
        max_chars = config.get("WEB_CHUNK_MAX_CHARS", 3000)
        min_chars = config.get("WEB_CHUNK_MIN_CHARS", 150)
        web_score = config.get("WEB_CHUNK_SCORE", 0.75)

        urls: List[str] = []
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=num_urls))
                urls = [r["href"] for r in results if r.get("href")]
        except Exception as e:
            logger.error("DuckDuckGo search failed: %s", e)

        for url in urls:
            try:
                headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                    )
                }
                resp = requests.get(url, headers=headers, timeout=timeout)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")

                for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
                    tag.decompose()

                doc_text = " ".join(soup.stripped_strings)
                doc_text = re.sub(r"\s+", " ", doc_text).strip()

                if len(doc_text) < min_chars:
                    continue
                if len(doc_text) > max_chars:
                    doc_text = doc_text[:max_chars]

                web_chunks.append(
                    RetrievedChunk(
                        id=f"web::{uuid.uuid4().hex}",
                        text=doc_text,
                        score=web_score,
                        metadata={
                            "source": url,
                            "chunk_index": 1,
                            "source_type": "web",
                        },
                        rank=1,
                    )
                )
            except requests.exceptions.Timeout:
                logger.warning("Timeout scraping %s - skipping.", url)
            except requests.exceptions.ConnectionError:
                logger.warning("Connection error scraping %s - skipping.", url)
            except Exception as e:
                logger.warning("Failed to scrape %s: %s", url, e)

        combined = state.get("retrieved_chunks", []) + web_chunks
        return {
            "retrieved_chunks": combined,
            "web_search_count": int(state.get("web_search_count", 0)) + 1,
        }

    def generator_node(state: AgenticRAGState):
        logger.info("--- NODE: GENERATOR ---")

        if state.get("domain_check") == "OFF_TOPIC":
            return {
                "generation": (
                    "I'm sorry, but your question does not appear to be related "
                    "to the legal domain. Please ask a legal question."
                )
            }

        best_chunks = sorted(
            state.get("retrieved_chunks", []),
            key=lambda x: x.score,
            reverse=True,
        )[:5]

        retrieved_context = format_context(best_chunks)
        memory_context = (state.get("memory_context") or "").strip()

        if memory_context:
            context = f"{memory_context}\n\n[Retrieved Context]\n{retrieved_context}"
        else:
            context = retrieved_context

        template_name = state.get("template_name") or "default_qa"
        answer_style = state.get("answer_style") or "normal"

        answer = _call_llm(
            question=state["original_query"],
            context=context,
            template_name=template_name,
            templates=templates,
            model=model_name,
        )
        answer = _postprocess_answer(answer, state["original_query"], answer_style)

        return {"generation": answer}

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
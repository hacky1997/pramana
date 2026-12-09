"""
Answer with numbered citations, verify, finalize.

verify = deterministic citation check (every [n] must exist; at least one cited)
       + LLM grounding check. A failed draft is regenerated once with feedback;
after MAX_VERIFY_ATTEMPTS the user gets an explicit "couldn't verify" answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langgraph.config import get_stream_writer

from legal_rag.agent.common import LLMCaller, fit_evidence, numbered_context
from legal_rag.agent.fast_path import SHORT_STYLES, _postprocess_answer
from legal_rag.agent.state import AgenticRAGState, Citation
from legal_rag.agent.tools import resolve_short_id
from legal_rag.llm import usage
from legal_rag.llm.providers import get_provider
from legal_rag.retrieval.search import RetrievedChunk
from legal_rag.settings import Settings

Node = Callable[[AgenticRAGState], dict[str, Any]]

NOT_FOUND = "Not found in the provided documents."
_NOT_FOUND_RE = re.compile(r"not found in the provided (documents|context)", re.I)
_CITE_RE = re.compile(r"\[(\d{1,2})\]")
UNAVAILABLE_MSG = (
    "The language model is unavailable right now, so I couldn't research this question. Please try again later."
)
UNVERIFIED_MSG = (
    "I couldn't produce an answer that is fully supported by the indexed documents. "
    "The closest sources are listed below."
)


def cited_numbers(text: str) -> list[int]:
    return list(dict.fromkeys(int(n) for n in _CITE_RE.findall(text)))


def check_citations(draft: str, n_evidence: int) -> str:
    """Deterministic verdict: no_answer | no_citations | bad_citations | ok.

    A draft that cites anything is an answer, even if it also says part of the question is
    "not found", it goes through the citation and grounding checks like any other answer.
    Only an uncited draft that says "not found" is a no-answer (and is shown as NOT_FOUND).
    """
    nums = cited_numbers(draft)
    if not nums:
        return "no_answer" if _NOT_FOUND_RE.search(draft) else "no_citations"
    if any(n < 1 or n > n_evidence for n in nums):
        return "bad_citations"
    return "ok"


def verifier_supports(reply: str) -> bool:
    """The verifier's verdict: its reply starts with SUPPORTED (evals/calibrate_verifier.py measures it)."""
    return reply.strip().upper().startswith("SUPPORTED")


def select_evidence(state: AgenticRAGState, top_n: int, cap: int) -> list[RetrievedChunk]:
    pool = list(state.get("retrieved_chunks") or [])
    if state.get("path") == "agent":
        chosen = [c for sid in state.get("evidence_ids") or [] if (c := resolve_short_id(pool, sid))]
        if chosen:
            return list({c.id: c for c in chosen}.values())[:cap]
        if state.get("agent_done") and state.get("evidence_ids") == [] and _finished_explicitly(state):
            return []  # the agent searched and concluded nothing supports an answer
        return sorted(pool, key=lambda c: c.score, reverse=True)[:cap]
    return sorted(pool, key=lambda c: c.score, reverse=True)[:top_n]


def _finished_explicitly(state: AgenticRAGState) -> bool:
    return any(e.get("tool") == "finish" for e in state.get("tool_log") or [])


def make_answer_nodes(config: Settings, llm: LLMCaller) -> dict[str, Node]:
    top_n, cap = config.generator_top_n, config.max_evidence_chunks

    def answer(state: AgenticRAGState) -> dict[str, Any]:
        evidence = select_evidence(state, top_n, cap)
        if not evidence:
            if state.get("error") and not _finished_explicitly(state):
                # Nothing was found because a call failed, don't report that as "not in the corpus".
                return {"draft": "", "evidence": [], "verdict": "unverified"}
            return {"draft": NOT_FOUND, "evidence": [], "verdict": ""}
        memory = (state.get("memory_context") or "").strip()
        # Fit by rank: the lowest-ranked chunks are dropped whole, and the numbers stay those cited.
        evidence = fit_evidence(evidence, config.max_context_chars - len(memory))
        context = numbered_context(evidence)
        if memory:
            context = f"(Conversation context, not a citable source)\n{memory}\n\n{context}"
        question = state["original_query"]
        if state.get("verifier_feedback"):
            question += (
                f"\n\n(A previous draft was rejected: {state['verifier_feedback']}. "
                "Only state what the documents support, and cite each claim.)"
            )
        # Stream tokens to the client when the graph runs in streaming mode (no-op writer otherwise).
        writer = get_stream_writer()
        writer({"type": "draft_start", "attempt": int(state.get("verify_attempts", 0)) + 1})
        r = llm.stream(
            "answer", state.get("template_name") or "default_qa", question, context, config.max_new_tokens,
            on_token=lambda t: writer({"type": "token", "text": t}),
        )  # fmt: skip
        if r.text is None:
            return {"draft": "", "evidence": evidence, "verdict": "unverified", "error": r.error or ""}
        return {"draft": r.text, "evidence": evidence}

    def verify(state: AgenticRAGState) -> dict[str, Any]:
        attempts = int(state.get("verify_attempts", 0)) + 1
        draft = state.get("draft", "")
        evidence = state.get("evidence") or []
        if not draft:
            return {"verdict": "unverified", "verify_attempts": attempts}
        det = check_citations(draft, len(evidence))
        if det == "no_answer":
            return {"verdict": "no_answer", "verify_attempts": attempts}
        if det != "ok":
            feedback = "it had no [n] citations" if det == "no_citations" else "it cited documents that don't exist"
            return {"verdict": det, "verifier_feedback": feedback, "verify_attempts": attempts}
        if not config.verify_answers:
            return {"verdict": "unverified", "verify_attempts": attempts}
        r = llm("verifier", "agent_verifier", f"{state['original_query']}\n\nAnswer to verify:\n{draft}",
                numbered_context(evidence), max_tokens=config.verify_max_tokens, reserve=0)  # fmt: skip
        if r.text is None:  # budget or provider failure: deliver, but say it wasn't verified
            return {"verdict": "unverified", "verify_attempts": attempts, "error": r.error or ""}
        if verifier_supports(r.text):
            return {"verdict": "supported", "verify_attempts": attempts}
        claim = r.text.split(":", 1)[1].strip() if ":" in r.text else "a claim was not supported"
        return {"verdict": "unsupported", "verifier_feedback": f"unsupported claim: {claim[:200]}",
                "verify_attempts": attempts}  # fmt: skip

    def finalize(state: AgenticRAGState) -> dict[str, Any]:
        evidence = state.get("evidence") or []
        verdict = state.get("verdict", "")
        draft = state.get("draft", "")
        if verdict == "unverified" and not draft and state.get("error"):
            text = UNAVAILABLE_MSG
            nums = list(range(1, min(len(evidence), 3) + 1))
        elif verdict in {"unsupported", "no_citations", "bad_citations"} or (verdict == "unverified" and not draft):
            text = UNVERIFIED_MSG if evidence else NOT_FOUND
            nums = list(range(1, min(len(evidence), 3) + 1))
        elif verdict == "no_answer":
            # Never show the draft itself: it carries no citations, so nothing in it was verified.
            text, nums = NOT_FOUND, []
        else:
            text = draft
            style = state.get("answer_style") or "normal"
            nums = cited_numbers(draft)
            if style in SHORT_STYLES:
                short = _postprocess_answer(_CITE_RE.sub("", draft).strip(), state["original_query"], style)
                text = f"{short} {''.join(f'[{n}]' for n in nums[:2])}".strip()
            else:
                text = _postprocess_answer(draft, state["original_query"], style)
        citations: list[Citation] = [
            Citation(
                n=n,
                chunk_id=evidence[n - 1].id,
                source=str(evidence[n - 1].metadata.get("source", "unknown")),
                chunk_index=evidence[n - 1].metadata.get("chunk_index", "?"),
                snippet=" ".join(evidence[n - 1].text.split())[:240],
            )
            for n in nums
            if 1 <= n <= len(evidence)
        ]
        scope = usage.current()
        note = state.get("budget_note", "")
        if scope and not note:
            why = usage.exhausted()
            note = why or ""
        return {
            "generation": text,
            "citations": citations,
            # The provider that answered (with a fallback chain, not the chain's name).
            "llm_provider": (scope.usage.answered_by if scope else None) or get_provider().name,
            "budget_note": note,
        }

    return {"answer": answer, "verify": verify, "finalize": finalize}

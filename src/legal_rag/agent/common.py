"""
Shared helpers for graph nodes: one guarded LLM call, numbered-context formatting.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from legal_rag.llm import usage
from legal_rag.llm.prompts import Templates, build_messages, generate_answer, shrink_text_middle
from legal_rag.llm.providers import LLMError, get_provider, strip_reasoning
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.search import RetrievedChunk

logger = get_logger(__name__)


@dataclass
class LLMResult:
    text: str | None
    error: str | None = None


class LLMCaller:
    """One templated completion; never raises. Budget-exhausted → error result."""

    # Templates that only classify or route the question: a long fact pattern is trimmed for them.
    CONTROL_TEMPLATES = frozenset({"agent_domain_checker", "agent_planner", "agent_rewriter"})

    def __init__(
        self, templates: Templates, temperature: float, max_context_chars: int, control_query_chars: int = 1500
    ) -> None:
        self.templates = templates
        self.temperature = temperature
        self.max_context_chars = max_context_chars
        self.control_query_chars = control_query_chars

    def __call__(
        self, node: str, template: str, question: str, context: str = "", max_tokens: int = 64, reserve: int = 0
    ) -> LLMResult:
        why = usage.exhausted(reserve_calls=reserve)
        if why:
            return LLMResult(None, f"{node}: skipped, {why}")
        if template in self.CONTROL_TEMPLATES:
            question = shrink_text_middle(question, self.control_query_chars)
        try:
            messages = build_messages(question, context, template, self.templates, self.max_context_chars)
            return LLMResult(generate_answer(messages, max_tokens, self.temperature, task=template))
        except (LLMError, KeyError, ValueError) as exc:
            msg = f"{node}: {type(exc).__name__}: {exc}"
            logger.error("LLM call failed - %s", msg)
            return LLMResult(None, msg)

    def stream(
        self,
        node: str,
        template: str,
        question: str,
        context: str,
        max_tokens: int,
        on_token: Callable[[str], None],
    ) -> LLMResult:
        """Like __call__, but tokens are passed to ``on_token`` as they arrive."""
        why = usage.exhausted()
        if why:
            return LLMResult(None, f"{node}: skipped, {why}")
        try:
            messages = build_messages(question, context, template, self.templates, self.max_context_chars)
            parts: list[str] = []
            for tok in get_provider().stream(messages, max_tokens, self.temperature, task=template):
                parts.append(tok)
                on_token(tok)
            text = strip_reasoning("".join(parts))
            if not text:
                raise LLMError("empty completion")
            return LLMResult(text)
        except (LLMError, KeyError, ValueError) as exc:
            msg = f"{node}: {type(exc).__name__}: {exc}"
            logger.error("LLM stream failed - %s", msg)
            return LLMResult(None, msg)


def parse_yes_no(text: str | None) -> str:
    """Verdict from the *start* of the reply; anything else is NO."""
    m = re.match(r"\W*(yes|no)\b", text or "", flags=re.I)
    return m.group(1).upper() if m else "NO"


def fit_evidence(chunks: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """The highest-ranked chunks that fit in ``max_chars`` of context, whole (review finding F9:
    cutting the middle of the context dropped the 3rd-6th ranked chunks, often the cited ones).
    The first chunk is always kept, shortened if it alone is too long."""
    out: list[RetrievedChunk] = []
    used = 0
    for c in chunks:
        size = len(c.text) + _HEADER_CHARS
        if out and used + size > max_chars:
            break
        if not out and size > max_chars:
            c = RetrievedChunk(id=c.id, text=c.text[: max(0, max_chars - _HEADER_CHARS)], score=c.score,
                               metadata=c.metadata, rank=c.rank, similarity=c.similarity)  # fmt: skip
        out.append(c)
        used += size
    return out


# Room for each chunk's "[n] source #idx" line in the numbered context.
_HEADER_CHARS = 120


def numbered_context(chunks: list[RetrievedChunk]) -> str:
    """'[n] source #idx' blocks - the numbers the answer must cite."""
    if not chunks:
        return "(no documents)"
    blocks = []
    for n, c in enumerate(chunks, start=1):
        src = c.metadata.get("source", "unknown")
        web = " (web page - less reliable)" if c.metadata.get("source_type") == "web" else ""
        blocks.append(f"[{n}] {src} #{c.metadata.get('chunk_index', '?')}{web}\n{c.text.strip()}")
    return "\n\n".join(blocks)

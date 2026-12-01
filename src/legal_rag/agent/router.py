"""
Routing: deterministic rules first, the LLM planner only for what rules can't decide.

fast  - one retrieval answers it: short-answer requests, a single provision or case.
agent - several lookups needed: comparisons, multiple provisions/cases, multi-step.
"""

from __future__ import annotations

import re

from legal_rag.retrieval.search import query_refs

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|contrast|distinguish|differ(?:ence|ences|ent|s)?|versus|vs\.?|as opposed to)\b"
    r"|\bboth\b|\bsimilarit(?:y|ies)\b",
    re.I,
)
_CASE_NAME_RE = re.compile(r"\b[A-Z][\w.&'-]*(?:\s+[A-Z&][\w.&'-]*)*\s+v(?:s)?\.\s+[A-Z]")


def rule_route(query: str, template_name: str, answer_style: str) -> tuple[str | None, str]:
    """(path, reason). path None → rules can't decide; ask the planner."""
    if answer_style in {"one_word", "one_sentence", "short"}:
        return "fast", "short-answer request"
    if template_name == "compare_clauses":
        return "agent", "comparison template"
    if _COMPARISON_RE.search(query):
        return "agent", "comparison wording"
    refs = {f"{k}:{n}" for k, n in query_refs(query)}
    cases = len(_CASE_NAME_RE.findall(query))
    if len(refs) >= 2 or cases >= 2 or (refs and cases):
        return "agent", "several provisions/cases named"
    if len(refs) == 1 or cases == 1:
        return "fast", "single provision/case named"
    return None, ""


def planner_route(planner_reply: str | None) -> tuple[str, str]:
    if planner_reply and re.search(r"\bCOMPLEX\b", planner_reply.upper()):
        return "agent", "planner: complex"
    if planner_reply is None:
        return "fast", "planner unavailable; default fast"
    return "fast", "planner: simple"

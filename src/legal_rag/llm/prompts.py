"""
Prompt templates and the single entry point for chat completions.

The model call is delegated to ``legal_rag.llm.providers``. Failures raise
``LLMError``; they are never returned as if they were an answer.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources

from legal_rag.llm.providers import LLMProvider, Message, get_provider
from legal_rag.obs.logging import get_logger

logger = get_logger(__name__)

Templates = dict[str, dict[str, str]]

DEFAULT_MAX_CONTEXT_CHARS = 12000


@lru_cache(maxsize=1)
def load_prompt_templates() -> Templates:
    """Templates ship inside the package (legal_rag/llm/templates.json)."""
    text = resources.files("legal_rag.llm").joinpath("templates.json").read_text(encoding="utf-8")
    data: Templates = json.loads(text)
    return data


def _resolve_template(template_name: str, templates: Templates) -> dict[str, str]:
    if template_name not in templates:
        logger.warning("Template '%s' not found. Falling back to 'default_qa'.", template_name)
        template_name = "default_qa"
    tmpl = templates[template_name]
    if "system_prompt" not in tmpl or "user_template" not in tmpl:
        raise KeyError(f"Template '{template_name}' must contain system_prompt and user_template")
    return tmpl


def shrink_text_middle(text: str, max_chars: int) -> str:
    """Keep the start and end of a long string."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n...[TRUNCATED]...\n" + text[-tail:]


def build_messages(
    question: str,
    context: str,
    template_name: str,
    templates: Templates,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[Message]:
    """Build a [system, user] message list.

    Only the *context* is trimmed to fit the budget - the question and the
    template instructions are always kept intact.
    """
    tmpl = _resolve_template(template_name, templates)
    context = shrink_text_middle(context, max_context_chars)
    system_text = tmpl["system_prompt"].strip()
    user_text = tmpl["user_template"].format(context=context, question=question).strip()
    return [("system", system_text), ("user", user_text)]


def generate_answer(
    messages: Sequence[Message],
    max_tokens: int = 512,
    temperature: float = 0.0,
    task: str | None = None,
    provider: LLMProvider | None = None,
) -> str:
    """Generate a completion. Raises ``LLMError`` on failure. Newlines are preserved."""
    llm = provider or get_provider()
    return llm.complete(list(messages), max_tokens, temperature, task=task).strip()

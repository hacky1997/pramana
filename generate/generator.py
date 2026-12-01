"""
generate/generator.py - prompt building and answer generation.

The actual model call is delegated to ``generate.providers`` (Groq API, local
Qwen, or the labelled mock). Failures raise ``LLMError``; they are never
returned as if they were an answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import utils
from generate.providers import LLMError, LLMProvider, Message, get_provider
from retrieve.retriever import RetrievedChunk, format_context

logger = utils.get_logger(__name__)

__all__ = [
    "LLMError",
    "build_messages",
    "build_prompt",
    "generate_answer",
    "load_generator",
    "load_prompt_templates",
    "rag_answer",
]

DEFAULT_MAX_CONTEXT_CHARS = 12000


def load_prompt_templates(templates_path: str = "prompt_templates.json") -> dict:
    path = Path(templates_path)
    if not path.exists():
        # Resolve relative to the project root so it works from any CWD.
        path = Path(__file__).resolve().parent.parent / templates_path
    if not path.exists():
        raise FileNotFoundError(f"Prompt templates not found: {templates_path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_template(template_name: str, templates: dict) -> dict:
    if template_name not in templates:
        logger.warning("Template '%s' not found. Falling back to 'default_qa'.", template_name)
        template_name = "default_qa"
    tmpl = templates[template_name]
    if "system_prompt" not in tmpl or "user_template" not in tmpl:
        raise KeyError(f"Template '{template_name}' must contain system_prompt and user_template")
    return tmpl


def _shrink_text_middle(text: str, max_chars: int) -> str:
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
    templates: dict,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> List[Message]:
    """Build a [system, user] message list.

    Only the *context* is trimmed to fit the budget - the question and the
    template instructions are always kept intact.
    """
    tmpl = _resolve_template(template_name, templates)
    context = _shrink_text_middle(context, max_context_chars)
    system_text = tmpl["system_prompt"].strip()
    user_text = tmpl["user_template"].format(context=context, question=question).strip()
    return [("system", system_text), ("user", user_text)]


def build_prompt(question: str, context: str, template_name: str, templates: dict) -> str:
    """Compatibility helper for older tests that expect a Phi-3 style prompt string."""
    (_, system_text), (_, user_text) = build_messages(question, context, template_name, templates)
    return (
        f"<|system|>\n{system_text}\n<|end|>\n"
        f"<|user|>\n{user_text}\n<|end|>\n"
        f"<|assistant|>\n"
    )


def _coerce_messages(prompt_or_messages: Union[str, Sequence[Any]]) -> List[Message]:
    if isinstance(prompt_or_messages, str):
        return [("user", prompt_or_messages)]
    out: List[Message] = []
    for item in prompt_or_messages:
        if isinstance(item, dict):
            out.append((str(item.get("role", "user")), str(item.get("content", ""))))
        else:
            role, content = item
            out.append((str(role), str(content)))
    return out


def generate_answer(
    prompt_or_messages: Union[str, Sequence[Any]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    task: Optional[str] = None,
    provider: Optional[LLMProvider] = None,
    **_: Any,
) -> str:
    """Generate a completion. Raises ``LLMError`` on failure.

    Newlines are preserved: chain-of-thought / structured templates and the UI
    rely on them.
    """
    llm = provider or get_provider()
    return llm.complete(_coerce_messages(prompt_or_messages), max_tokens, temperature, task=task).strip()


def rag_answer(
    question: str,
    chunks: List[RetrievedChunk],
    template_name: str = "default_qa",
    templates: Optional[dict] = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    **_: Any,
) -> Dict[str, Any]:
    """Single-shot (non-agentic) RAG helper used by the experiments and smoke test."""
    if templates is None:
        templates = load_prompt_templates("prompt_templates.json")
    context = format_context(chunks)
    messages = build_messages(question, context, template_name, templates)
    llm = get_provider()
    answer = generate_answer(messages, max_tokens=max_tokens, temperature=temperature,
                             task=template_name, provider=llm)
    return {
        "question": question,
        "answer": answer,
        "context": context,
        "sources": [chunk.metadata for chunk in chunks],
        "template_used": template_name,
        "model_used": llm.name,
    }


def load_generator(config: Optional[Dict[str, Any]] = None, *_: Any, **__: Any) -> LLMProvider:
    """Initialise the LLM provider at startup so configuration errors surface early."""
    if config is not None and not isinstance(config, dict):
        # Legacy call style load_generator(model_name, device): use the global config.
        config = None
    return get_provider(config)

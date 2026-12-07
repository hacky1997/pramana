"""
The one place every LLM call is accounted for.

Each provider method runs its request inside ``llm_call(...)``. When the call ends, however
it ends (success, error, a stream the consumer stopped early), the meter:

  * records it in the run's budget (llm/usage.py): a failed or cut-short call still counts
    as a call, so a stream that is abandoned can no longer slip past RUN_MAX_LLM_CALLS;
  * counts tokens from the provider's own usage report, or, when the provider sent none
    (a stream cut before its last chunk, the mock), estimates them and says so
    (``estimated``), so the token budget does not leak either;
  * updates the Prometheus counters by provider and model;
  * reports a ``generation`` to the observer (Langfuse, when configured).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from legal_rag.llm import usage
from legal_rag.obs import metrics

# DECISION: ~4 characters per token for English text with OpenAI-style BPE tokenizers. Used
# only when a provider reports no usage, and every such count is flagged ``estimated``.
CHARS_PER_TOKEN = 4


def prompt_chars(messages: Sequence[Any], tools: Sequence[dict[str, Any]] | None = None) -> int:
    """Characters sent: message contents (chat dicts or (role, text) pairs) plus tool schemas."""
    n = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else m[1]
        n += len(content) if isinstance(content, str) else len(json.dumps(content, default=str))
        if isinstance(m, dict) and m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"], default=str))
    return n + (len(json.dumps(list(tools), default=str)) if tools else 0)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


@dataclass
class Call:
    provider: str
    model: str
    kind: str  # complete | stream | tools
    task: str | None
    prompt_chars: int
    messages: Sequence[Any] = ()  # what was sent (a reference; to a trace only with LANGFUSE_/LANGSMITH_CAPTURE_IO)
    text: list[str] = field(default_factory=list)  # what came back
    completion_chars: int = 0
    prompt_tokens: int | None = None  # from the provider; None = not reported
    completion_tokens: int | None = None
    reasoning_tokens: int = 0
    attempts: int = 0
    finish_reason: str | None = None
    outcome: str = "ok"  # ok | error | cancelled

    def add_text(self, text: str) -> None:
        """Text received (for the estimate when the provider reports no usage)."""
        self.completion_chars += len(text)
        self.text.append(text)

    def set_usage(self, u: Any) -> None:
        """The provider's usage report (OpenAI-style object or dict); ignored if absent."""
        if u is None:
            return
        prompt, completion = _field(u, "prompt_tokens"), _field(u, "completion_tokens")
        if prompt is None and completion is None:
            return
        self.prompt_tokens, self.completion_tokens = int(prompt or 0), int(completion or 0)
        details = _field(u, "completion_tokens_details")
        reasoning = _field(details, "reasoning_tokens") if details is not None else None
        self.reasoning_tokens = int(reasoning or 0)

    def set_counts(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Exact counts from a local tokenizer."""
        self.prompt_tokens, self.completion_tokens = int(prompt_tokens), int(completion_tokens)

    def tokens(self) -> tuple[int, int, int, bool]:
        """(prompt, completion, reasoning, estimated)."""
        if self.prompt_tokens is not None:
            return self.prompt_tokens, self.completion_tokens or 0, self.reasoning_tokens, False
        if self.outcome == "error" and not self.completion_chars:
            return 0, 0, 0, False  # failed before any answer: nothing generated, nothing to bill
        return (math.ceil(self.prompt_chars / CHARS_PER_TOKEN), math.ceil(self.completion_chars / CHARS_PER_TOKEN),
                0, True)  # fmt: skip


@contextmanager
def llm_call(
    provider: str, model: str, kind: str, messages: Sequence[Any],
    tools: Sequence[dict[str, Any]] | None = None, task: str | None = None,
) -> Iterator[Call]:  # fmt: skip
    """Account for one LLM call (see the module docstring). Use it around the whole request,
    including reading a stream: in a generator, closing the generator ends the call."""
    from legal_rag.obs.tracing import observer

    call = Call(provider, model, kind, task, prompt_chars(messages, tools), messages)
    generation = observer().generation(call)
    try:
        yield call
    except GeneratorExit:
        call.outcome = "cancelled"
        raise
    except BaseException:
        call.outcome = "error"
        raise
    finally:
        _finish(call)
        generation.end(call)


def _finish(call: Call) -> None:
    prompt, completion, reasoning, estimated = call.tokens()
    usage.record(
        prompt, completion, provider=call.provider, model=call.model, reasoning_tokens=reasoning,
        estimated=estimated, ok=call.outcome != "error",
    )  # fmt: skip
    metrics.LLM_CALLS.labels(call.provider, call.model, call.outcome).inc()
    for kind, n in (("prompt", prompt), ("completion", completion), ("reasoning", reasoning)):
        if n:
            metrics.LLM_TOKENS.labels(call.provider, call.model, kind).inc(n)
    if estimated:
        metrics.LLM_TOKENS_ESTIMATED.labels(call.provider, call.model).inc(prompt + completion)

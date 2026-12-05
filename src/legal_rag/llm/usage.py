"""
Per-run LLM usage and budget, scoped with context variables.

Each API request / CLI turn / eval item runs inside ``run_scope(...)``. Every LLM call
goes through ``llm/meter.py``, which records it here (``record``) when it ends, success or
not; graph nodes call ``exhausted()`` before spending more. Context variables keep
concurrent requests separate.

This is the enforcement side: it stops a run that is about to overspend. Observability
(traces, cost, per-user spend) is Langfuse's job (obs/langfuse.py), which only sees the
spend after the fact.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from legal_rag.settings import Settings, get_settings


@dataclass
class ModelUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass
class Usage:
    calls: int = 0  # every LLM call, failed ones included (they count against the call budget)
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0  # part of completion_tokens, when the provider reports it
    estimated: bool = False  # some counts were estimated (no usage from the provider)
    answered_by: str | None = None  # provider of the last successful call
    by_model: dict[str, ModelUsage] = field(default_factory=dict)  # "provider:model" -> usage

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "failed_llm_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated": self.estimated,
            "by_model": {k: vars(v).copy() for k, v in self.by_model.items()},
        }


@dataclass
class Budget:
    max_calls: int
    max_tokens: int
    deadline: float  # time.monotonic() value

    @classmethod
    def from_settings(cls, config: Settings) -> Budget:
        return cls(config.run_max_llm_calls, config.run_max_tokens, time.monotonic() + config.run_timeout_s)


@dataclass
class RunScope:
    budget: Budget
    usage: Usage = field(default_factory=Usage)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_scope: ContextVar[RunScope | None] = ContextVar("legal_rag_run_scope", default=None)


@contextmanager
def run_scope(
    config: Settings | None = None, *, max_calls: int | None = None, max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> Iterator[RunScope]:  # fmt: skip
    """A fresh meter and budget for one run. Limits come from ``config`` (RUN_MAX_LLM_CALLS,
    RUN_MAX_TOKENS, RUN_TIMEOUT_S); the keyword arguments override single limits."""
    budget = Budget.from_settings(config or get_settings())
    if max_calls is not None:
        budget.max_calls = max_calls
    if max_tokens is not None:
        budget.max_tokens = max_tokens
    if timeout_s is not None:
        budget.deadline = time.monotonic() + timeout_s
    scope = RunScope(budget=budget)
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


def current() -> RunScope | None:
    return _scope.get()


def record(
    prompt_tokens: int = 0, completion_tokens: int = 0, *, provider: str = "unknown", model: str = "unknown",
    reasoning_tokens: int = 0, estimated: bool = False, ok: bool = True,
) -> None:  # fmt: skip
    """One finished LLM call (llm/meter.py calls this; outside a run scope it is ignored)."""
    scope = _scope.get()
    if scope is None:
        return
    with scope.lock:
        u = scope.usage
        u.calls += 1
        u.failed_calls += 0 if ok else 1
        u.prompt_tokens += prompt_tokens
        u.completion_tokens += completion_tokens
        u.reasoning_tokens += reasoning_tokens
        u.estimated = u.estimated or estimated
        if ok:
            u.answered_by = provider
        m = u.by_model.setdefault(f"{provider}:{model}", ModelUsage())
        m.calls += 1
        m.prompt_tokens += prompt_tokens
        m.completion_tokens += completion_tokens
        m.reasoning_tokens += reasoning_tokens


def time_left() -> float | None:
    """Seconds until the run's deadline (never negative), or None outside a run scope.
    Slow non-LLM work (web fetches, tool calls) bounds its own waits with this."""
    scope = _scope.get()
    if scope is None:
        return None
    return max(0.0, scope.budget.deadline - time.monotonic())


def exhausted(reserve_calls: int = 0) -> str | None:
    """Why the run must stop spending, or None. ``reserve_calls`` keeps room for
    the calls still needed to finish (answer + verify).

    The token limit is checked before a call, not during one: a run just under it can start
    one more call and end above it by at most that call's tokens (its prompt plus max_tokens)."""
    scope = _scope.get()
    if scope is None:
        return None
    u, b = scope.usage, scope.budget
    if u.calls + reserve_calls >= b.max_calls:
        return f"LLM call budget reached ({u.calls}/{b.max_calls})"
    if u.total_tokens >= b.max_tokens:
        return f"token budget reached ({u.total_tokens}/{b.max_tokens})"
    if time.monotonic() >= b.deadline:
        return "time budget reached"
    return None

"""
Per-run LLM usage and budget, scoped with context variables.

Each API request / CLI turn / eval item runs inside ``run_scope(...)``. Providers
call ``record(...)`` after every completion; graph nodes call ``exhausted()``
before spending more. Context variables keep concurrent requests separate.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Budget:
    max_calls: int = 30
    max_tokens: int = 60_000
    deadline: float = field(default_factory=lambda: time.monotonic() + 90.0)


@dataclass
class RunScope:
    usage: Usage = field(default_factory=Usage)
    budget: Budget = field(default_factory=Budget)


_scope: ContextVar[RunScope | None] = ContextVar("legal_rag_run_scope", default=None)


@contextmanager
def run_scope(max_calls: int = 30, max_tokens: int = 60_000, timeout_s: float = 90.0) -> Iterator[RunScope]:
    scope = RunScope(budget=Budget(max_calls, max_tokens, time.monotonic() + timeout_s))
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


def current() -> RunScope | None:
    return _scope.get()


def record(prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
    scope = _scope.get()
    if scope is not None:
        scope.usage.calls += 1
        scope.usage.prompt_tokens += prompt_tokens
        scope.usage.completion_tokens += completion_tokens


def time_left() -> float | None:
    """Seconds until the run's deadline (never negative), or None outside a run scope.
    Slow non-LLM work (web fetches, tool calls) bounds its own waits with this."""
    scope = _scope.get()
    if scope is None:
        return None
    return max(0.0, scope.budget.deadline - time.monotonic())


def exhausted(reserve_calls: int = 0) -> str | None:
    """Why the run must stop spending, or None. ``reserve_calls`` keeps room for
    the calls still needed to finish (answer + verify)."""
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

"""Every LLM call is accounted for, however it ends (llm/meter.py)."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import openai
import pytest

from legal_rag.llm import usage
from legal_rag.llm.providers import FallbackProvider, LLMError, MockProvider, build_provider
from legal_rag.obs import metrics
from tests.unit.fakes import make_settings
from tests.unit.test_compat_provider import _REQ, _provider, _resp, _scripted, _status


def _value(counter: Any, **labels: str) -> float:
    return float(counter.labels(**labels)._value.get())


def _chunk(text: str | None, u: Any = None) -> Any:
    return NS(choices=[NS(delta=NS(content=text), finish_reason=None)] if text is not None else [], usage=u)


def _scope() -> Any:
    return usage.run_scope(max_calls=10, max_tokens=10_000, timeout_s=30)


def test_a_stream_stopped_early_still_counts_the_call_with_estimated_tokens():
    last = _chunk(None, NS(prompt_tokens=50, completion_tokens=9))
    p, _ = _provider(iter([_chunk("Section "), _chunk("420 of the code"), last]))
    before = _value(metrics.LLM_CALLS, provider="cerebras", model="m", outcome="cancelled")
    with _scope() as scope:
        gen = p.stream([("user", "x" * 400)], 32, 0.0)
        assert next(gen) == "Section "
        gen.close()  # the consumer stops before the chunk that carries the usage
        u = scope.usage
        assert u.calls == 1 and u.failed_calls == 0
        assert u.estimated and u.prompt_tokens == 100 and u.completion_tokens == 2  # 400 chars / 4, 8 chars / 4
    assert _value(metrics.LLM_CALLS, provider="cerebras", model="m", outcome="cancelled") == before + 1


def test_a_groq_stream_stopped_early_is_counted_too():
    """Groq sends usage only on its last chunk (x_groq.usage); before the meter, an abandoned
    Groq stream recorded neither the call nor its tokens."""
    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k"))
    chunks = [NS(choices=[NS(delta=NS(content="Sec"), finish_reason=None)], x_groq=None),
              NS(choices=[NS(delta=NS(content="tion"), finish_reason="stop")],
                 x_groq=NS(usage=NS(prompt_tokens=30, completion_tokens=2)))]  # fmt: skip
    _scripted(p, lambda kw: iter(list(chunks)))
    with _scope() as scope:
        gen = p.stream([("user", "q" * 40)], 8, 0.0)
        next(gen)
        gen.close()
        assert scope.usage.calls == 1 and scope.usage.estimated
    with _scope() as scope:  # read to the end: Groq's own counts, not an estimate
        assert "".join(p.stream([("user", "q")], 8, 0.0)) == "Section"
        assert (scope.usage.prompt_tokens, scope.usage.completion_tokens, scope.usage.estimated) == (30, 2, False)


def test_a_stream_that_breaks_midway_is_a_failed_call_with_what_it_produced():
    def broken() -> Any:
        yield _chunk("partial answer")
        raise openai.APIConnectionError(request=_REQ)

    p, _ = _provider(lambda kw: broken())
    with _scope() as scope, pytest.raises(LLMError, match="stream failed"):
        list(p.stream([("user", "q" * 40)], 32, 0.0))
    assert scope.usage.calls == 1 and scope.usage.failed_calls == 1
    assert scope.usage.completion_tokens == 4 and scope.usage.estimated  # "partial answer" = 14 chars


def test_a_request_that_fails_before_any_answer_counts_a_call_but_no_tokens():
    p, _ = _provider(None)
    _scripted(p, _status(openai.AuthenticationError, 401))
    with _scope() as scope, pytest.raises(LLMError):
        p.complete([("user", "q" * 400)], 8, 0.0)
    assert (scope.usage.calls, scope.usage.failed_calls, scope.usage.total_tokens) == (1, 1, 0)
    assert not scope.usage.estimated and scope.usage.answered_by is None


def test_retries_are_attempts_not_calls():
    p, _ = _provider(None, retries=2, max_wait=0.01)
    ok0 = _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="ok")
    e503 = _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="503")
    conn = _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="connection")
    _scripted(p, openai.APIConnectionError(request=_REQ), _status(openai.InternalServerError, 503), _resp("ok"))
    with _scope() as scope:
        assert p.complete([("user", "q")], 8, 0.0) == "ok"
        assert scope.usage.calls == 1 and scope.usage.total_tokens == 13  # the budget pays for one call
    assert _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="ok") == ok0 + 1
    assert _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="503") == e503 + 1
    assert _value(metrics.LLM_ATTEMPTS, provider="cerebras", status="connection") == conn + 1


def test_reasoning_tokens_and_per_model_counters_are_recorded():
    resp = _resp("yes")
    resp.usage = NS(prompt_tokens=20, completion_tokens=12, completion_tokens_details=NS(reasoning_tokens=9))
    p, _ = _provider(resp)
    before = _value(metrics.LLM_TOKENS, provider="cerebras", model="m", kind="reasoning")
    with _scope() as scope:
        p.complete([("user", "q")], 8, 0.0)
        assert scope.usage.reasoning_tokens == 9
        assert scope.usage.as_dict()["by_model"] == {
            "cerebras:m": {"calls": 1, "prompt_tokens": 20, "completion_tokens": 12, "reasoning_tokens": 9}
        }
    assert _value(metrics.LLM_TOKENS, provider="cerebras", model="m", kind="reasoning") == before + 9


def test_fallback_reports_the_provider_that_answered_and_counts_the_failed_one():
    backup = MockProvider()
    p, _ = _provider(None)
    p.name = "groq"
    _scripted(p, _status(openai.InternalServerError, 503))
    chain = FallbackProvider([p, backup], cooldown_s=60)
    with _scope() as scope:
        assert "MOCK" in chain.complete([("user", "Query: q")], 8, 0.0)
        u = scope.usage
        assert u.answered_by == "mock" and (u.calls, u.failed_calls) == (2, 1)
        totals = u.as_dict()["by_model"]
        assert sum(m["calls"] for m in totals.values()) == u.calls
        assert sum(m["prompt_tokens"] for m in totals.values()) == u.prompt_tokens


def test_the_mock_flags_its_counts_as_estimated():
    with _scope() as scope:
        MockProvider().complete([("user", "Query: what is bail?")], 8, 0.0)
        u = scope.usage
        assert u.estimated and u.calls == 1 and u.prompt_tokens > 0 and u.completion_tokens > 0


def test_budget_limits_come_from_settings():
    cfg = make_settings(run_max_llm_calls=7, run_max_tokens=1234, run_timeout_s=33)
    with usage.run_scope(cfg) as scope:
        assert (scope.budget.max_calls, scope.budget.max_tokens) == (7, 1234)
        assert 32 < usage.time_left() <= 33

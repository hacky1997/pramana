"""LLM layer: reasoning stripping, usage scopes, mock tool calling."""

from __future__ import annotations

import time

import pytest

from legal_rag.llm import usage
from legal_rag.llm.providers import AssistantTurn, MockProvider, ToolCall, strip_reasoning


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("YES", "YES"),
        ("<think>\nlet me see</think>\nYES", "YES"),
        ("<think>truncated reasoning with no end", ""),  # cut off inside the block
        ("reasoning from a template-opened block</think>LEGAL", "LEGAL"),  # orphan closing tag
        ("<think></think>\n\nSUPPORTED", "SUPPORTED"),
    ],
)
def test_strip_reasoning(raw, expected):
    assert strip_reasoning(raw) == expected


def test_usage_scope_isolated_and_budgeted():
    usage.record(100, 10)  # outside any scope: ignored, no error
    with usage.run_scope(max_calls=3, max_tokens=1000, timeout_s=60) as scope:
        assert usage.exhausted() is None
        usage.record(100, 10)
        usage.record(100, 10)
        assert scope.usage.calls == 2 and scope.usage.total_tokens == 220
        assert usage.exhausted(reserve_calls=1) is not None  # 2 + 1 reserved >= 3
        with usage.run_scope() as inner:
            assert inner.usage.calls == 0  # nested scope starts clean
        assert usage.current() is scope
    assert usage.current() is None


def test_time_budget():
    with usage.run_scope(timeout_s=60) as scope:
        scope.budget.deadline = time.monotonic() - 1
        assert usage.exhausted() == "time budget reached"


def test_mock_agent_searches_then_finishes():
    m = MockProvider()
    first = m.complete_with_tools([{"role": "user", "content": "What is force majeure?"}], [], 100, 0.0)
    assert first.tool_calls[0].name == "search_corpus"
    msgs = [{"role": "user", "content": "q"}, first.as_message(), {"role": "tool", "content": "[c1] a\n\n[c2] b"}]
    second = m.complete_with_tools(msgs, [], 100, 0.0)
    assert second.tool_calls[0].name == "finish" and second.tool_calls[0].arguments == {"evidence": ["c1", "c2"]}


def test_assistant_turn_serialises_tool_calls_for_the_next_request():
    msg = AssistantTurn("", [ToolCall("id1", "search_corpus", {"query": "x"})]).as_message()
    assert msg["tool_calls"][0]["function"] == {"name": "search_corpus", "arguments": '{"query": "x"}'}

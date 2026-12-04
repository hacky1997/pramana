"""OpenAICompatProvider against a fake OpenAI client (offline)."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import httpx
import openai
import pytest

from legal_rag.llm import usage
from legal_rag.llm.providers import LLMError, OpenAICompatProvider, build_provider
from tests.unit.fakes import make_settings


class FakeCompletions:
    def __init__(self, result: Any) -> None:
        self.result, self.calls = result, []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result(kwargs) if callable(self.result) else self.result


def _provider(result: Any, effort: str | None = None) -> tuple[OpenAICompatProvider, FakeCompletions]:
    p = OpenAICompatProvider("cerebras", "https://example.invalid/v1", "k", "m", reasoning_effort=effort)
    fake = FakeCompletions(result)
    p._client = NS(chat=NS(completions=fake))  # type: ignore[assignment]
    return p, fake


def _resp(content: str | None, tool_calls: Any = None) -> Any:
    msg = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=10, completion_tokens=3))


def test_complete_sends_reasoning_effort_and_records_usage():
    p, fake = _provider(_resp("<think>hmm</think>yes"), effort="none")
    with usage.run_scope(max_calls=5, max_tokens=1000, timeout_s=30):
        assert p.complete([("user", "q")], max_tokens=8, temperature=0.0) == "yes"
        assert usage.current().usage.total_tokens == 13
    assert fake.calls[0]["reasoning_effort"] == "none" and fake.calls[0]["model"] == "m"


def test_reasoning_effort_omitted_when_unset():
    p, fake = _provider(_resp("ok"))
    p.complete([("user", "q")], max_tokens=8, temperature=0.0)
    assert "reasoning_effort" not in fake.calls[0]


def test_empty_completion_is_an_error_not_an_answer():
    p, _ = _provider(_resp(None))
    with pytest.raises(LLMError, match="empty completion"):
        p.complete([("user", "q")], max_tokens=8, temperature=0.0)


def test_api_error_becomes_llm_error():
    p, _ = _provider(openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")))
    with pytest.raises(LLMError, match="cerebras request failed"):
        p.complete([("user", "q")], max_tokens=8, temperature=0.0)


def test_tool_calls_parsed_including_bad_arguments():
    calls = [
        NS(id="1", function=NS(name="search_corpus", arguments='{"query": "420"}')),
        NS(id="2", function=NS(name="read_chunk", arguments="{not json")),
    ]
    p, fake = _provider(_resp("", calls))
    turn = p.complete_with_tools([{"role": "user", "content": "q"}], [{"type": "function"}], 64, 0.0)
    assert [c.name for c in turn.tool_calls] == ["search_corpus", "read_chunk"]
    assert turn.tool_calls[0].arguments == {"query": "420"} and turn.tool_calls[1].error
    assert fake.calls[0]["tool_choice"] == "auto"


def test_stream_drops_think_blocks_and_records_final_usage():
    def chunk(text: str | None, u: Any = None) -> Any:
        return NS(choices=[NS(delta=NS(content=text))] if text is not None else [], usage=u)

    chunks = [
        chunk("<think>x"),
        chunk("y</think>Sec"),
        chunk("tion 420"),
        chunk(None, NS(prompt_tokens=4, completion_tokens=2)),
    ]
    p, fake = _provider(iter(chunks))
    with usage.run_scope(max_calls=5, max_tokens=1000, timeout_s=30):
        assert "".join(p.stream([("user", "q")], 32, 0.0)) == "Section 420"
        assert usage.current().usage.total_tokens == 6
    assert fake.calls[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "deltas,expected",
    [
        (["<think>plan</think>The answer is [1]."], "The answer is [1]."),  # both tags in one delta
        (["Hi <think>x", "y</think> there"], "Hi  there"),  # text before the tag is kept
        (["<thi", "nk>secret</think>ok"], "ok"),  # opening tag split across deltas
        (["<think>a</th", "ink>ok"], "ok"),  # closing tag split across deltas
        (["a<think>1</think>b<think>2</think>c"], "abc"),  # several blocks
        (["x <", "b> y"], "x <b> y"),  # a held-back '<' that isn't a tag is released
        (["ends with <"], "ends with <"),
        (["<think>never closed"], ""),
    ],
)
def test_drop_think_handles_tags_anywhere(deltas, expected):
    from legal_rag.llm.providers import _drop_think

    assert "".join(_drop_think(iter(deltas))) == expected


@pytest.mark.parametrize("name,env", [("cerebras", "CEREBRAS_API_KEY"), ("gemini", "GOOGLE_API_KEY")])
def test_build_provider_requires_key(name, env):
    with pytest.raises(LLMError, match=env):
        build_provider(make_settings(llm_provider=name))


def test_build_provider_uses_settings_endpoint():
    cfg = make_settings(llm_provider="gemini", google_api_key="k", gemini_model="gemini-x")
    p = build_provider(cfg)
    assert isinstance(p, OpenAICompatProvider) and p.name == "gemini" and p.model == "gemini-x"
    assert str(p._client.base_url).startswith("https://generativelanguage.googleapis.com")


def test_pacing_spaces_requests(monkeypatch):
    import legal_rag.llm.providers as prov

    clock = {"t": 100.0}
    sleeps: list[float] = []
    monkeypatch.setattr(prov.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(prov.time, "sleep", lambda s: sleeps.append(round(s, 3)))
    p = OpenAICompatProvider("gemini", "https://example.invalid/v1", "k", "m", rpm=30)  # one call / 2 s
    for _ in range(3):
        p._pace()
    assert sleeps == [2.0, 4.0]


def test_settings_drive_retrieval_and_tool_limits():
    from legal_rag.agent.tools import tool_specs

    cfg = make_settings(candidate_pool_factor=4, candidate_pool_min=12, agent_search_k=3, agent_search_max_k=6)
    assert cfg.candidate_pool(2) == 12 and cfg.candidate_pool(5) == 20
    k_spec = tool_specs(cfg)[0]["function"]["parameters"]["properties"]["k"]
    assert k_spec["maximum"] == 6 and "default 3" in k_spec["description"]


def test_stream_with_usage_on_every_chunk_counts_one_call():
    """Gemini reports the running usage total on every chunk: still one call, final totals."""

    def chunk(text: str, n: int) -> Any:
        return NS(choices=[NS(delta=NS(content=text))], usage=NS(prompt_tokens=10, completion_tokens=n))

    p, _ = _provider(iter([chunk("Sec", 1), chunk("tion", 2), chunk(" 420", 3)]))
    with usage.run_scope(max_calls=5, max_tokens=1000, timeout_s=30):
        assert "".join(p.stream([("user", "q")], 32, 0.0)) == "Section 420"
        u = usage.current().usage
        assert u.calls == 1 and u.total_tokens == 13

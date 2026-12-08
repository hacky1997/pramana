"""OpenAICompatProvider against a fake OpenAI client (offline)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace as NS
from typing import Any

import httpx
import openai
import pytest

from legal_rag.llm import meter, usage
from legal_rag.llm.providers import (
    LLMError,
    MockProvider,
    OpenAICompatProvider,
    available_providers,
    build_provider,
    get_provider,
    set_provider,
    use_provider,
)  # fmt: skip
from tests.unit.fakes import make_settings


class FakeCompletions:
    def __init__(self, result: Any) -> None:
        self.result, self.calls = result, []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result(kwargs) if callable(self.result) else self.result


def _provider(
    result: Any, effort: str | None = None, retries: int = 0, max_wait: float = 10.0
) -> tuple[OpenAICompatProvider, FakeCompletions]:
    p = OpenAICompatProvider("cerebras", "https://example.invalid/v1", "k", "m", reasoning_effort=effort,
                             max_retries=retries, retry_max_wait=max_wait)  # fmt: skip
    fake = FakeCompletions(result)
    p._client = NS(chat=NS(completions=fake))  # type: ignore[assignment]
    return p, fake


def _call() -> meter.Call:
    return meter.Call("local", "m", "complete", None, 1)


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


def test_a_request_can_choose_a_keyed_provider_which_answers_alone():
    cfg = make_settings(llm_provider="groq", groq_api_key="k", google_api_key="k", llm_fallback_providers=["groq"])
    assert available_providers(cfg) == ["groq", "gemini"]
    default = MockProvider()
    set_provider(default)
    try:
        with use_provider("gemini", cfg):
            chosen = get_provider()
            assert isinstance(chosen, OpenAICompatProvider) and chosen.name == "gemini"  # alone: no fallback chain
        assert get_provider() is default  # only inside the block
        with use_provider(None, cfg):
            assert get_provider() is default
    finally:
        set_provider(None)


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


# ─── reasoning is switched off at the provider (stripping is only a backstop) ──


def test_groq_asks_the_api_not_to_return_reasoning_on_every_call():
    from legal_rag.llm.providers import GroqProvider

    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k"))
    assert isinstance(p, GroqProvider)
    fake = FakeCompletions(lambda kw: iter([]) if kw.get("stream") else _resp("YES"))
    p._client = NS(chat=NS(completions=fake))  # type: ignore[assignment]
    p.complete([("user", "q")], max_tokens=8, temperature=0.0)
    p.complete_with_tools([{"role": "user", "content": "q"}], [], max_tokens=8, temperature=0.0)
    list(p.stream([("user", "q")], max_tokens=8, temperature=0.0))
    assert len(fake.calls) == 3
    assert all(c["reasoning_effort"] == "none" and c["reasoning_format"] == "hidden" for c in fake.calls)


def test_groq_reasoning_options_can_be_turned_off_for_models_without_them():
    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k", groq_reasoning_effort="",
                                     groq_reasoning_format=None))  # fmt: skip
    fake = FakeCompletions(_resp("ok"))
    p._client = NS(chat=NS(completions=fake))  # type: ignore[assignment]
    p.complete([("user", "q")], max_tokens=8, temperature=0.0)
    assert "reasoning_effort" not in fake.calls[0] and "reasoning_format" not in fake.calls[0]


def test_local_model_template_is_told_not_to_think():
    from legal_rag.llm.providers import LocalQwenProvider

    seen = {}

    class Tok:
        pad_token_id = 0

        def apply_chat_template(self, chat, **kw):
            seen.update(kw)
            raise ValueError("stop here")  # only the template arguments matter

    p = LocalQwenProvider.__new__(LocalQwenProvider)
    p._tokenizer, p.enable_thinking = Tok(), False
    with pytest.raises(LLMError, match="prompt could not be built"):  # a template error is an LLM failure
        p._generate(_call(), [{"role": "user", "content": "q"}], max_tokens=8, temperature=0.0)
    assert seen["enable_thinking"] is False


# ─── guardrails shared by every hosted API ────────────────────────────────────

_REQ = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def _status(cls: Any, code: int, message: str = "boom", headers: dict[str, str] | None = None) -> Any:
    return cls(message, response=httpx.Response(code, request=_REQ, headers=headers or {}), body=None)


class Script:
    """create() raises or returns the next scripted item; records every call."""

    def __init__(self, *items: Any) -> None:
        self.items, self.calls = list(items), []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item(kwargs) if callable(item) else item


def _scripted(p: Any, *items: Any) -> Script:
    script = Script(*items)
    p._client = NS(chat=NS(completions=script))
    return script


def test_a_reasoning_option_the_model_rejects_is_dropped_for_good(caplog):
    p, _ = _provider(None, effort="none")

    def reject_effort(kw):
        if "reasoning_effort" in kw:
            raise _status(openai.BadRequestError, 400, "Unsupported value: 'reasoning_effort' does not support 'none'")
        return _resp("ok")

    script = _scripted(p, reject_effort)
    assert p.complete([("user", "q")], 8, 0.0) == "ok"
    assert p.complete([("user", "q")], 8, 0.0) == "ok"
    assert ["reasoning_effort" in c for c in script.calls] == [True, False, False]  # one failed request, ever
    assert "rejected ['reasoning_effort']" in caplog.text


def test_groq_options_are_dropped_one_error_at_a_time():
    """Groq names one rejected option per error (seen live with allam-2-7b): format, then effort."""
    import groq

    def model(supported):
        def create(kw):
            for k in ("reasoning_format", "reasoning_effort"):
                if k in kw and k not in supported:
                    raise _status(groq.BadRequestError, 400, f"`{k}` is not supported with this model")
            return _resp("ok")

        return create

    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k", llm_max_retries=0))
    script = _scripted(p, model(supported={"reasoning_effort"}))
    p.complete([("user", "q")], 8, 0.0)
    assert script.calls[-1]["reasoning_effort"] == "none" and "reasoning_format" not in script.calls[-1]

    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k", llm_max_retries=0))
    script = _scripted(p, model(supported=set()))
    assert p.complete([("user", "q")], 8, 0.0) == "ok"
    assert len(script.calls) == 3 and p._optional == {}
    p.complete([("user", "q")], 8, 0.0)
    assert len(script.calls) == 4  # later requests go straight through


def test_a_bad_request_not_caused_by_the_options_keeps_them_and_fails():
    p, _ = _provider(None, effort="none")
    script = _scripted(p, _status(openai.BadRequestError, 400, "context length exceeded"))
    with pytest.raises(LLMError, match="BadRequestError") as err:
        p.complete([("user", "q")], 8, 0.0)
    assert not err.value.transient and len(script.calls) == 2  # with, then without the options
    assert "context length" in str(err.value)
    assert p._optional == {"reasoning_effort": "none"}


def test_transient_failures_are_retried_and_permanent_ones_are_not():
    p, _ = _provider(None, retries=2, max_wait=0.01)
    script = _scripted(
        p, openai.APIConnectionError(request=_REQ), _status(openai.InternalServerError, 503), _resp("ok")
    )
    assert p.complete([("user", "q")], 8, 0.0) == "ok" and len(script.calls) == 3

    script = _scripted(p, _status(openai.AuthenticationError, 401))
    with pytest.raises(LLMError, match="AuthenticationError") as err:
        p.complete([("user", "q")], 8, 0.0)
    assert len(script.calls) == 1 and not err.value.transient


def test_retry_after_is_honoured_and_a_long_one_fails_fast():
    p, _ = _provider(None, retries=1, max_wait=1.0)
    script = _scripted(p, _status(openai.RateLimitError, 429, headers={"retry-after": "0.2"}), _resp("ok"))
    t0 = time.monotonic()
    assert p.complete([("user", "q")], 8, 0.0) == "ok"
    assert time.monotonic() - t0 >= 0.2 and len(script.calls) == 2

    script = _scripted(p, _status(openai.RateLimitError, 429, headers={"retry-after": "30"}))
    t0 = time.monotonic()
    with pytest.raises(LLMError) as err:
        p.complete([("user", "q")], 8, 0.0)
    assert err.value.transient and len(script.calls) == 1 and time.monotonic() - t0 < 0.5


def test_attempts_are_bounded_by_the_runs_deadline():
    p, _ = _provider(None, retries=5, max_wait=5.0)
    script = _scripted(p, _status(openai.RateLimitError, 429, headers={"retry-after": "2"}))
    t0 = time.monotonic()
    with usage.run_scope(timeout_s=1.0), pytest.raises(LLMError):
        p.complete([("user", "q")], 8, 0.0)
    assert len(script.calls) == 1 and time.monotonic() - t0 < 0.5  # a 2 s wait cannot fit in 1 s
    assert script.calls[0]["timeout"] <= 1.0  # the attempt itself is cut to the time left

    with usage.run_scope(timeout_s=0), pytest.raises(LLMError, match="time budget"):
        p.complete([("user", "q")], 8, 0.0)
    assert len(script.calls) == 1  # out of time: no request sent


def test_connection_lost_mid_stream_is_an_llm_error():
    def chunks():
        yield NS(choices=[NS(delta=NS(content="Section"))], usage=None)
        raise httpx.RemoteProtocolError("peer closed connection")

    p, _ = _provider(chunks())
    out: list[str] = []
    with pytest.raises(LLMError, match="stream failed") as err:
        for tok in p.stream([("user", "q")], 32, 0.0):
            out.append(tok)
    assert out == ["Section"] and err.value.transient


def test_stream_stops_at_the_runs_deadline():
    def slow():
        for word in ["a ", "b ", "c "]:
            time.sleep(0.3)
            yield NS(choices=[NS(delta=NS(content=word))], usage=None)

    p, _ = _provider(slow())
    out: list[str] = []
    with usage.run_scope(timeout_s=0.5), pytest.raises(LLMError, match="time budget"):
        for tok in p.stream([("user", "q")], 32, 0.0):
            out.append(tok)
    assert out == ["a "]


def test_groq_tool_turn_with_no_choices_is_an_llm_error():
    p = build_provider(make_settings(llm_provider="groq", groq_api_key="k"))
    _scripted(p, NS(choices=[], usage=None))
    with pytest.raises(LLMError, match="no choices"):
        p.complete_with_tools([{"role": "user", "content": "q"}], [], 8, 0.0)


def test_local_generation_stops_at_the_runs_deadline():
    from legal_rag.llm.providers import LocalQwenProvider

    seen = {}

    class Stop(RuntimeError):
        pass

    class Model:
        def generate(self, **kw):
            seen.update(kw)
            raise Stop("captured")

    class Tok:
        pad_token_id = 0

        def apply_chat_template(self, chat, **kw):
            return "prompt"

        def __call__(self, prompt, return_tensors):
            import torch

            return {"input_ids": torch.zeros((1, 3), dtype=torch.long)}

    p = LocalQwenProvider.__new__(LocalQwenProvider)
    p._tokenizer, p._model, p.enable_thinking, p.max_input_tokens, p.device = Tok(), Model(), False, 100, "cpu"
    p._lock = __import__("threading").Lock()
    with usage.run_scope(timeout_s=5.0), pytest.raises(LLMError, match="generation failed"):
        p._generate(_call(), [{"role": "user", "content": "q"}], max_tokens=8, temperature=0.0)
    assert 0 < seen["max_time"] <= 5.0


# ─── fallback chain ───────────────────────────────────────────────────────────


class Flaky:
    def __init__(self, name: str, fail: LLMError | None = None, stream_fail_after: int | None = None) -> None:
        self.name, self.fail, self.stream_fail_after, self.calls = name, fail, stream_fail_after, 0

    def complete(self, messages, max_tokens, temperature, task=None):
        self.calls += 1
        if self.fail:
            raise self.fail
        return f"from {self.name}"

    def complete_with_tools(self, messages, tools, max_tokens, temperature):
        from legal_rag.llm.providers import AssistantTurn

        return AssistantTurn(self.complete(messages, max_tokens, temperature))

    def stream(self, messages, max_tokens, temperature, task=None):
        self.calls += 1
        if self.fail and self.stream_fail_after is None:
            raise self.fail
        for i, word in enumerate(["from ", self.name]):
            if self.stream_fail_after is not None and i >= self.stream_fail_after:
                raise LLMError("cut", transient=True)
            yield word


def test_fallback_answers_and_a_transiently_failed_provider_rests(monkeypatch):
    from legal_rag.llm.providers import FallbackProvider

    clock = {"t": 1000.0}
    monkeypatch.setattr("legal_rag.llm.providers.time.monotonic", lambda: clock["t"])
    down, backup = Flaky("groq", LLMError("503", transient=True)), Flaky("cerebras")
    chain = FallbackProvider([down, backup], cooldown_s=60)
    assert chain.name == "groq>cerebras"
    assert chain.complete([("user", "q")], 8, 0.0) == "from cerebras"
    assert chain.complete_with_tools([], [], 8, 0.0).content == "from cerebras"
    assert down.calls == 1  # resting: the second request went straight to the backup
    clock["t"] += 61
    chain.complete([("user", "q")], 8, 0.0)
    assert down.calls == 2  # tried again after the cooldown


def test_fallback_after_a_permanent_error_does_not_rest_the_provider():
    from legal_rag.llm.providers import FallbackProvider

    bad, backup = Flaky("groq", LLMError("401")), Flaky("cerebras")
    chain = FallbackProvider([bad, backup], cooldown_s=60)
    chain.complete([("user", "q")], 8, 0.0)
    chain.complete([("user", "q")], 8, 0.0)
    assert bad.calls == 2


def test_fallback_errors_when_every_provider_fails_and_stops_when_out_of_time():
    from legal_rag.llm.providers import FallbackProvider

    a, b = Flaky("groq", LLMError("x", transient=True)), Flaky("cerebras", LLMError("y", transient=True))
    with pytest.raises(LLMError, match=r"every LLM provider failed: groq: x \| cerebras: y"):
        FallbackProvider([a, b], 60).complete([("user", "q")], 8, 0.0)

    a, b = Flaky("groq", LLMError("time budget reached")), Flaky("cerebras")
    with usage.run_scope(timeout_s=0), pytest.raises(LLMError):
        FallbackProvider([a, b], 60).complete([("user", "q")], 8, 0.0)
    assert b.calls == 0


def test_stream_fails_over_only_before_the_first_token():
    from legal_rag.llm.providers import FallbackProvider

    chain = FallbackProvider([Flaky("groq", LLMError("503", transient=True)), Flaky("cerebras")], 60)
    assert "".join(chain.stream([("user", "q")], 8, 0.0)) == "from cerebras"

    backup = Flaky("cerebras")
    chain = FallbackProvider([Flaky("groq", stream_fail_after=1), backup], 60)
    out: list[str] = []
    with pytest.raises(LLMError, match="cut"):
        for tok in chain.stream([("user", "q")], 8, 0.0):
            out.append(tok)
    assert out == ["from "] and backup.calls == 0  # text already shown: no silent switch


def test_build_provider_makes_the_chain_and_skips_fallbacks_without_keys(caplog):
    from legal_rag.llm.providers import FallbackProvider

    cfg = make_settings(llm_provider="groq", groq_api_key="k", cerebras_api_key="c",
                        llm_fallback_providers="cerebras, gemini")  # fmt: skip
    chain = build_provider(cfg)
    assert isinstance(chain, FallbackProvider) and chain.name == "groq>cerebras"
    assert "gemini is not usable" in caplog.text
    assert not isinstance(build_provider(make_settings(llm_provider="groq", groq_api_key="k")), FallbackProvider)


def test_unknown_fallback_provider_is_a_settings_error():
    with pytest.raises(ValueError, match="llm_fallback_providers"):
        make_settings(llm_fallback_providers="groq,anthropik")


def test_provider_specific_tool_call_fields_go_back_on_the_next_turn():
    """Gemini returns a thought_signature with each function call and rejects the next turn
    without it (HTTP 400 "Function call is missing a thought_signature")."""
    from openai.types.chat import ChatCompletionMessageToolCall

    sig = {"google": {"thought_signature": "EqMBCqAB"}}
    raw = ChatCompletionMessageToolCall.model_validate(
        {"id": "call_1", "type": "function", "function": {"name": "search_corpus", "arguments": '{"query": "x"}'},
         "extra_content": sig}
    )  # fmt: skip
    p, _ = _provider(NS(choices=[NS(message=NS(content="", tool_calls=[raw]))], usage=None))
    turn = p.complete_with_tools([{"role": "user", "content": "q"}], [], 64, 0.0)
    (call,) = turn.as_message()["tool_calls"]
    assert (
        call["extra_content"] == sig
        and call["id"] == "call_1"
        and json.loads(call["function"]["arguments"]) == {"query": "x"}
    )
    plain = ChatCompletionMessageToolCall.model_validate(
        {"id": "c2", "type": "function", "function": {"name": "finish", "arguments": "{}"}}
    )
    p2, _ = _provider(NS(choices=[NS(message=NS(content="", tool_calls=[plain]))], usage=None))
    assert set(p2.complete_with_tools([], [], 64, 0.0).as_message()["tool_calls"][0]) == {"id", "type", "function"}


@pytest.mark.parametrize("status", [401, 402, 403])
def test_an_account_level_error_marks_the_provider_unavailable(status):
    p, _ = _provider(None)
    _scripted(p, _status(openai.APIStatusError, status, "Payment required to access this resource"))
    with pytest.raises(LLMError) as err:
        p.complete([("user", "q")], 8, 0.0)
    assert err.value.unavailable and not err.value.transient


def test_fallback_rests_a_provider_the_account_cannot_use(monkeypatch):
    """Seen live: Cerebras answered 402 on every call, and the chain tried it again each time."""
    from legal_rag.llm.providers import FallbackProvider

    clock = {"t": 1000.0}
    monkeypatch.setattr("legal_rag.llm.providers.time.monotonic", lambda: clock["t"])
    broke, backup = Flaky("cerebras", LLMError("402 payment required", unavailable=True)), Flaky("gemini")
    chain = FallbackProvider([broke, backup], cooldown_s=60)
    for _ in range(5):
        assert chain.complete([("user", "q")], 8, 0.0) == "from gemini"
    assert broke.calls == 1  # not asked again while it rests
    clock["t"] += 61
    chain.complete([("user", "q")], 8, 0.0)
    assert broke.calls == 2  # tried again after the cooldown (credit may have been added)


def test_openai_gets_max_completion_tokens_and_other_apis_max_tokens():
    """OpenAI's current models reject max_tokens (seen live with gpt-5.4-mini, 2026-12-08)."""
    p, fake = _provider(_resp("ok"))
    p.name = "openai"
    p.complete([("user", "q")], 8, 0.0)
    p.complete_with_tools([{"role": "user", "content": "q"}], [], 8, 0.0)
    assert all(c.get("max_completion_tokens") == 8 and "max_tokens" not in c for c in fake.calls)
    p, fake = _provider(_resp("ok"))  # cerebras
    p.complete([("user", "q")], 8, 0.0)
    assert fake.calls[0]["max_tokens"] == 8 and "max_completion_tokens" not in fake.calls[0]


def test_a_bad_request_naming_no_option_does_not_drop_the_options_for_later_requests(caplog):
    """Seen live with Groq: a malformed tool call (400, names no option) made the provider stop
    sending its reasoning options for good, because the retry without them happened to succeed."""
    p, _ = _provider(None, effort="none")
    script = _scripted(p, _status(openai.BadRequestError, 400, "tool call validation failed"), _resp("ok"))
    assert p.complete([("user", "q")], 8, 0.0) == "ok"
    p.complete([("user", "q")], 8, 0.0)
    assert ["reasoning_effort" in c for c in script.calls] == [True, False, True]
    assert p._optional == {"reasoning_effort": "none"} and "rejected" not in caplog.text

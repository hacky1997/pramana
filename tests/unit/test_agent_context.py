"""The agent's prompt stays bounded: earlier tool results are sent as digests (review finding F1)."""

from __future__ import annotations

import itertools
import json

from legal_rag.agent.agent_loop import compact_history, wrap_untrusted


def _call(cid: str, name: str) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}]}  # fmt: skip


def _round(n: int) -> list[dict]:
    body = "\n\n".join(f"[c{n * 5 + i}] legalbench/cuad/acme.txt #{i}\n" + f"clause text {n}-{i} " * 80
                       for i in range(1, 6))  # fmt: skip
    return [
        _call(f"t{n}", "search_corpus"),
        {"role": "tool", "tool_call_id": f"t{n}", "content": wrap_untrusted(body)},
    ]  # fmt: skip


def _history(rounds: int) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "the question " * 50}]
    for n in range(rounds):
        msgs += _round(n)
    return msgs


def _size(msgs: list[dict]) -> int:
    return len(json.dumps(msgs))


def test_only_the_last_round_is_sent_in_full():
    msgs = _history(4)
    sent = compact_history(msgs, keep_rounds=1, body_chars=100)
    assert sent[:2] == msgs[:2] and sent[-2:] == msgs[-2:]  # system, user, the latest round: unchanged
    for m in sent[2:-2]:
        if m["role"] == "tool":
            assert "shortened" in m["content"] and m["content"].startswith("<tool_result")
            assert len(m["content"]) < len(msgs[sent.index(m)]["content"]) / 3
    ids = [f"[c{n * 5 + i}]" for n in range(4) for i in range(1, 6)]
    assert all(any(i in m["content"] for m in sent if m["role"] == "tool") for i in ids)  # every id still citable
    assert msgs == _history(4)  # the state's history is not modified


def test_prompt_growth_is_linear_not_quadratic():
    full = [_size(_history(n)) for n in range(1, 7)]
    sent = [_size(compact_history(_history(n), keep_rounds=1, body_chars=100)) for n in range(1, 7)]
    steps = [b - a for a, b in itertools.pairwise(sent)]
    assert max(steps) < 1.2 * min(steps)  # each extra round adds about the same (a digest)
    assert sent[-1] < full[-1] / 3
    assert sum(sent) < sum(full) / 2  # total over a 6-step run (each turn re-sends the history): 61k vs 148k chars


def test_nothing_is_shortened_while_there_is_one_round_or_keep_covers_all():
    assert compact_history(_history(1), keep_rounds=1, body_chars=50) == _history(1)
    assert compact_history(_history(3), keep_rounds=3, body_chars=50) == _history(3)


def test_digest_keeps_its_untrusted_wrapper_even_for_odd_content():
    odd = {"role": "tool", "tool_call_id": "x", "content": wrap_untrusted("no ids here " * 100)}
    msgs = [*_history(1), _call("x", "web_search"), odd]
    msgs += _round(9)
    sent = compact_history(msgs, keep_rounds=1, body_chars=40)
    shortened = [m["content"] for m in sent if m["role"] == "tool"][:2]
    assert all(c.startswith("<tool_result") or c.endswith(" …") for c in shortened)


def test_the_agent_sends_the_compacted_view(config, collection, scripted):
    from legal_rag.agent.graph import create_agentic_rag_graph, run_query
    from legal_rag.agent.state import build_initial_state
    from legal_rag.llm.prompts import load_prompt_templates
    from tests.unit.fakes import EMB

    p = scripted(agent=[[("search_corpus", {"query": f"term {i}", "k": 5})] for i in range(3)]
                 + [[("finish", {"evidence": ["c1"]})]])  # fmt: skip
    seen: list[int] = []
    real = p.complete_with_tools

    def spy(messages, tools, max_tokens, temperature):
        seen.append(sum(len(str(m.get("content", ""))) for m in messages))
        return real(messages, tools, max_tokens, temperature)

    p.complete_with_tools = spy  # type: ignore[method-assign]
    cfg = config.model_copy(update={"agent_digest_chars": 40, "max_agent_steps": 6})
    app = create_agentic_rag_graph(cfg, collection, EMB, load_prompt_templates())
    final = run_query(app, build_initial_state("Compare force majeure and frustration of purpose"), cfg)
    full = sum(len(str(m.get("content", ""))) for m in final["agent_messages"][:-1])
    assert len(seen) == 4 and seen[-1] < full  # the last turn was sent less than the full history

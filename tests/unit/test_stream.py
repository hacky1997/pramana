"""SSE streaming end-to-end through the real service (fake embedder, mock/scripted LLM)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from legal_rag.agent.graph import create_agentic_rag_graph
from legal_rag.api import app as app_mod
from legal_rag.api.ratelimit import TokenBucket
from legal_rag.api.service import LoadedIndex, RAGService
from legal_rag.llm.prompts import load_prompt_templates
from tests.unit.fakes import EMB, make_settings


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture()
def client(monkeypatch, collection, tmp_path):
    return api_client(monkeypatch, collection, tmp_path)


def api_client(monkeypatch, collection, tmp_path) -> TestClient:
    """The API in front of a real RAGService (fake embedder, mock LLM)."""
    cfg = make_settings(memory_db_path=tmp_path / "mem.db", vector_db_dir=tmp_path / "db")
    svc = RAGService()
    svc.config, svc.is_ready, svc.provider_name = cfg, True, "mock"
    graph = create_agentic_rag_graph(cfg, collection, EMB, load_prompt_templates())
    svc._loaded = LoadedIndex(graph, collection, EMB.model_name, collection.name, "", 0.0)
    monkeypatch.setattr(app_mod, "rag_service", svc)
    monkeypatch.setattr(app_mod, "limiter", TokenBucket(600, 100))
    return TestClient(app_mod.app)


def test_stream_emits_steps_tokens_and_final(client):
    r = client.post("/chat/stream", json={"query": "How can a party terminate the agreement?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "final"
    steps = [d["node"] for k, d in events if k == "step"]
    assert steps[:3] == ["guard", "policy", "route"] and steps[-1] == "finalize"
    tokens = "".join(d["text"] for k, d in events if k == "token")
    final = events[-1][1]
    assert tokens.strip().startswith("[MOCK LLM")
    assert final["verdict"] == "supported" and final["citations"] and final["path"] == "fast"
    assert final["session_id"] == events[0][1]["session_id"]


def test_stream_shows_agent_tool_calls(client):
    events = parse_sse(client.post("/chat/stream", json={"query": "Compare notice and wagering rules"}).text)
    tool_events = [t for k, d in events if k == "step" for t in d.get("tools", [])]
    assert [t["tool"] for t in tool_events] == ["search_corpus", "finish"]


def test_follow_up_uses_session_memory(client):
    first = client.post("/chat", json={"query": "How can a party terminate the agreement?"}).json()
    sid = first["session_id"]
    second = client.post("/chat", json={"query": "And what about that notice?", "session_id": sid}).json()
    assert second["session_id"] == sid
    other = client.post("/chat", json={"query": "And what about that notice?"}).json()
    assert other["session_id"] != sid

    svc = app_mod.rag_service
    turns = svc._memory("ip:testclient", sid).get_recent_turns(10)
    assert [t.role for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[0].content == "How can a party terminate the agreement?"
    # The other session sees none of it.
    assert len(svc._memory("ip:testclient", other["session_id"]).get_recent_turns(10)) == 2


def test_follow_up_in_a_session_is_rewritten_with_that_sessions_history(client, scripted):
    prompts = []
    p = scripted(replies={"agent_contextualizer": lambda u: prompts.append(u) or "How much notice ends the agreement?"})
    sid = client.post("/chat", json={"query": "How can a party terminate the agreement?"}).json()["session_id"]
    assert "agent_contextualizer" not in p.calls  # first turn: no history, no extra call

    client.post("/chat", json={"query": "How much notice?", "session_id": sid})
    assert p.calls.count("agent_contextualizer") == 1
    assert "User: How can a party terminate the agreement?" in prompts[0]

    client.post("/chat", json={"query": "How much notice?"})  # a new session has no history
    assert p.calls.count("agent_contextualizer") == 1

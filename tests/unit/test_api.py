"""HTTP API: validation and readiness (service stubbed)."""

from __future__ import annotations

import pytest


@pytest.fixture()
def api(monkeypatch):
    from fastapi.testclient import TestClient

    from legal_rag.api import app as app_mod

    calls = {}

    def fake_chat(**kwargs):
        calls.update(kwargs)
        return {
            "answer": "ok",
            "sources": [],
            "latency": 0.0,
            "loops": 0,
            "web_searches": 0,
            "llm_provider": "mock",
            "error": None,
        }

    monkeypatch.setattr(app_mod.rag_service, "is_ready", True)
    monkeypatch.setattr(app_mod.rag_service, "chat", fake_chat)
    return TestClient(app_mod.app), calls, app_mod


def test_api_validates_input(api):
    client, calls, _ = api
    assert client.post("/chat", json={"query": ""}).status_code == 422
    assert client.post("/chat", json={"query": "   "}).status_code == 422
    assert client.post("/chat", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/chat", json={"query": "x", "template_name": "agent_grader"}).status_code == 422
    assert client.post("/chat", json={"query": "x" * 5000}).status_code == 422
    r = client.post("/chat", json={"query": "What is a contract?", "top_k": 4, "template_name": "compare_clauses"})
    assert r.status_code == 200
    assert calls["top_k"] == 4 and calls["template_name"] == "compare_clauses"


def test_api_returns_503_until_ready(api, monkeypatch):
    client, _, app_mod = api
    monkeypatch.setattr(app_mod.rag_service, "is_ready", False)
    assert client.post("/chat", json={"query": "hello"}).status_code == 503

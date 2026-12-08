"""HTTP API: validation, auth, rate limit, headers, chunks, readiness (service stubbed)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from legal_rag.api import app as app_mod
from legal_rag.api import auth as auth_mod
from legal_rag.api.ratelimit import TokenBucket
from tests.unit.fakes import make_settings

OK = {
    "answer": "ok [1]", "citations": [], "path": "fast", "route_reason": "", "verdict": "supported",
    "tool_calls": [], "latency": 0.1, "usage": {"llm_calls": 3}, "web_searches": 0, "llm_provider": "mock",
    "budget_note": None, "error": None, "request_id": "r", "session_id": "s" * 24,
}  # fmt: skip


@pytest.fixture()
def api(monkeypatch):
    calls = {}

    def fake_chat(body, who, request_id):
        calls.update(body=body, who=who, request_id=request_id)
        return {**OK, "request_id": request_id}

    monkeypatch.setattr(app_mod.rag_service, "is_ready", True)
    monkeypatch.setattr(app_mod.rag_service, "chat", fake_chat)
    chunk = {"chunk_id": "abc", "source": "legal/a.txt", "chunk_index": 0, "text": "body"}
    monkeypatch.setattr(app_mod.rag_service, "get_chunk", lambda cid: chunk if cid == "abc" else None)
    monkeypatch.setattr(app_mod, "limiter", TokenBucket(per_minute=600, burst=100))
    return TestClient(app_mod.app), calls


def test_validation(api):
    client, calls = api
    bad_bodies = [
        {"query": ""},
        {"query": "   "},
        {"query": "x", "top_k": 0},
        {"query": "x", "template_name": "agent_grader"},
        {"query": "x" * 9000},  # over MAX_QUERY_CHARS (8000: real fact patterns are long)
        {"query": "x", "session_id": "short"},
    ]
    for bad in bad_bodies:
        assert client.post("/chat", json=bad).status_code == 422, bad
    r = client.post("/chat", json={"query": "What is a contract?", "top_k": 4, "template_name": "compare_clauses"})
    assert r.status_code == 200
    assert calls["body"].top_k == 4 and calls["body"].template_name == "compare_clauses"


def test_request_id_and_security_headers(api):
    client, calls = api
    r = client.post("/chat", json={"query": "hi"}, headers={"X-Request-ID": "client-req-0001"})
    assert r.headers["X-Request-ID"] == "client-req-0001" == r.json()["request_id"] == calls["request_id"]
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    r = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert len(r.headers["X-Request-ID"]) == 32  # replaced with a fresh id


def test_body_size_limit(api):
    client, _ = api
    r = client.post("/chat", content=b"{" + b" " * 20_000 + b"}", headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert len(r.headers["X-Request-ID"]) == 32  # still carries a request id


def test_body_size_limit_applies_without_content_length(api):
    """A chunked upload declares no length; the bytes themselves are counted."""
    client, calls = api

    def chunked(body: bytes):
        for i in range(0, len(body), 1000):
            yield body[i : i + 1000]

    big = b'{"query": "hi"' + b" " * 20_000 + b"}"  # valid JSON, over the limit
    r = client.post("/chat", content=chunked(big), headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and not calls  # the handler never ran
    assert len(r.headers["X-Request-ID"]) == 32

    r = client.post("/chat", content=chunked(b'{"query": "hi"}'), headers={"Content-Type": "application/json"})
    assert r.status_code == 200 and calls["body"].query == "hi"


def test_api_key_auth(api, monkeypatch):
    client, calls = api
    monkeypatch.setattr(auth_mod, "get_settings", lambda: make_settings(auth_mode="api_key", api_keys="k1,k2"))
    assert client.post("/chat", json={"query": "hi"}).status_code == 401
    assert client.post("/chat", json={"query": "hi"}, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/chat", json={"query": "hi"}, headers={"Authorization": "Bearer k2"}).status_code == 200
    assert calls["who"].startswith("key:") and "k2" not in calls["who"]
    assert client.post("/chat", json={"query": "hi"}, headers={"X-API-Key": "k1"}).status_code == 200
    assert client.get("/chunks/abc").status_code == 401


def test_rate_limit(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(app_mod, "limiter", TokenBucket(per_minute=1, burst=2))
    codes = [client.post("/chat", json={"query": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = client.post("/chat", json={"query": "hi"})
    assert int(r.headers["Retry-After"]) > 0


@pytest.mark.parametrize("trusted, expected", [("*", [200, 200]), ("10.9.9.9", [200, 429])])
def test_behind_a_proxy_rate_limit_is_per_client_only_when_the_proxy_is_trusted(api, monkeypatch, trusted, expected):
    """uvicorn's proxy-header handling, as FORWARDED_ALLOW_IPS configures it in deployment."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setattr(app_mod, "limiter", TokenBucket(per_minute=1, burst=1))
    client = TestClient(ProxyHeadersMiddleware(app_mod.app, trusted_hosts=trusted))
    codes = [
        client.post("/chat", json={"query": "hi"}, headers={"X-Forwarded-For": ip}).status_code
        for ip in ("203.0.113.1", "203.0.113.2")
    ]
    assert codes == expected  # untrusted: both look like the proxy and share one bucket


def test_token_bucket_refills():
    b = TokenBucket(per_minute=60, burst=1)
    assert b.take("k", now=0.0) == 0.0
    assert b.take("k", now=0.1) > 0
    assert b.take("k", now=1.2) == 0.0  # 1 token/second


def test_chunks_and_readiness(api, monkeypatch):
    client, _ = api
    assert client.get("/chunks/abc").json()["text"] == "body"
    assert client.get("/chunks/missing").status_code == 404
    assert client.get("/health").json() == {"status": "ok"}
    monkeypatch.setattr(app_mod.rag_service, "is_ready", False)
    assert client.get("/ready").status_code == 503
    assert client.post("/chat", json={"query": "hello"}).status_code == 503


def test_a_question_may_name_a_provider_that_has_a_key(api, monkeypatch):
    client, calls = api
    monkeypatch.setattr(app_mod, "available_providers", lambda cfg: ["gemini"])
    assert client.post("/chat", json={"query": "hi", "llm_provider": "nope"}).status_code == 422
    r = client.post("/chat", json={"query": "hi", "llm_provider": "groq"})
    assert r.status_code == 422 and "no API key" in r.json()["detail"] and not calls
    assert client.post("/chat", json={"query": "hi", "llm_provider": "gemini"}).status_code == 200
    assert calls["body"].llm_provider == "gemini"
    assert client.get("/ready").json()["llm_providers"] == ["gemini"]


def test_metrics_endpoint(api):
    client, _ = api
    body = client.get("/metrics").text
    assert "rag_requests_total" in body and "rag_http_rejects_total" in body


def test_only_the_upload_path_gets_the_larger_body_limit():
    import asyncio

    from legal_rag.api.bodylimit import BodyLimitMiddleware

    seen: list[str] = []

    async def app(scope, receive, send):
        seen.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    mw = BodyLimitMiddleware(app, max_bytes=100, path_limits={"/admin/documents": 10_000})

    def status(path: str, size: int) -> int:
        sent: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": b"x" * size, "more_body": False}

        async def send(msg):
            sent.append(msg)

        scope = {"type": "http", "path": path, "headers": [(b"content-length", str(size).encode())]}
        asyncio.run(mw(scope, receive, send))
        return sent[0]["status"]

    assert status("/admin/documents", 5_000) == 200
    assert status("/chat", 5_000) == 413
    assert status("/admin/documents/x", 5_000) == 413  # exact path only
    assert status("/admin/documents", 20_000) == 413

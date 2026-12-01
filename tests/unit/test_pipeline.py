"""
Offline unit/integration tests: no model downloads, no API keys, no network.

A deterministic hashing embedder stands in for LegalBERT and an in-memory
Chroma collection stands in for the persisted vector DB.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import chromadb
import numpy as np
import pytest

import legal_rag.retrieval.search as retriever_mod
from legal_rag.agent.edges import make_edges
from legal_rag.agent.fast_path import (
    _infer_answer_style,
    _normalise_short_answer,
    _parse_domain,
    _parse_yes_no,
)
from legal_rag.agent.graph import create_agentic_rag_graph
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.llm.providers import MOCK_PREFIX, LLMError, MockProvider, set_provider
from legal_rag.settings import Settings
from legal_rag.web.search import is_public_http_url

DIM = 64

DOCS = {
    "contract.txt": [
        "Either party may terminate this Agreement upon 30 days written notice to the other party.",
        "Section 30 of the Contract Act deals with wagering agreements, which are void.",
        "Section 3 describes communication, acceptance and revocation of proposals.",
    ],
    "privacy.txt": [
        "Personal data must be processed lawfully, fairly and in a transparent manner.",
        "Data subjects have the right to erasure of personal data without undue delay.",
    ],
}


def fake_embed(texts: Sequence[str], *_args, **_kwargs) -> np.ndarray:
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-9, None)


@pytest.fixture()
def collection(monkeypatch):
    monkeypatch.setattr(retriever_mod, "embed_texts", fake_embed)
    client = chromadb.EphemeralClient()
    name = f"t_{np.random.randint(1e9)}"
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    ids, texts, metas = [], [], []
    for src, chunks in DOCS.items():
        for i, text in enumerate(chunks):
            ids.append(f"{src}::{i}")
            texts.append(text)
            metas.append({"source": src, "chunk_index": i})
    col.add(ids=ids, documents=texts, metadatas=metas, embeddings=fake_embed(texts).tolist())
    yield col
    client.delete_collection(name)


def make_settings(**overrides) -> Settings:
    base = dict(
        device="cpu",
        max_rewrite_loops=2,
        web_search_enabled=False,
        top_k=3,
        hybrid_alpha=0.6,
        generator_top_n=3,
        exact_ref_boost=0.15,
        max_new_tokens=64,
        temperature=0.0,
        max_context_chars=4000,
        llm_provider="mock",
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture()
def config():
    return make_settings()


@pytest.fixture(autouse=True)
def _reset_provider():
    set_provider(MockProvider())
    yield
    set_provider(None)


# ─────────────────────────── query understanding ─────────────────────────────


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is the notice period for contract termination?", "normal"),
        ("What does the Act say about the rule of law?", "normal"),
        ("Which section of the IPC deals with murder?", "short"),
        ("Give me only the section number for theft", "short"),
        ("Explain wagering agreements in one sentence", "one_sentence"),
        ("Is this contract void? Answer in one word", "one_word"),
    ],
)
def test_answer_style_detection(query, expected):
    assert _infer_answer_style(query, "default_qa") == expected


def test_short_answer_only_extracts_requested_reference():
    q = "Which section covers wagering agreements?"
    assert _normalise_short_answer("It is covered by Section 30 of the Act.", q, "short") == "Section 30"
    # No provision asked for → never turn an arbitrary number into "Section N".
    q2 = "What is the notice period? Answer in one sentence"
    ans = "The notice period is 30 days. It must be in writing."
    assert _normalise_short_answer(ans, q2, "one_sentence") == "The notice period is 30 days."
    assert _normalise_short_answer("Not found in the provided context.", q, "short").startswith("Not found")


@pytest.mark.parametrize(
    "text,expected",
    [("YES", "YES"), ("Yes.", "YES"), ("NO, although yes appears later", "NO"), ("", "NO"), ("maybe", "NO")],
)
def test_parse_yes_no(text, expected):
    assert _parse_yes_no(text) == expected


def test_parse_domain():
    assert _parse_domain("OFF_TOPIC") == "OFF_TOPIC"
    assert _parse_domain("LEGAL") == "LEGAL"
    assert _parse_domain("") == "LEGAL"


# ─────────────────────────── retrieval ───────────────────────────────────────


def test_exact_reference_uses_word_boundaries():
    f = retriever_mod._contains_exact_legal_reference
    assert not f("What is section 3?", "Section 30 deals with wagering.")
    assert f("What is section 3?", "Section 3 describes communication.")
    assert f("IPC 302 punishment", "Under Section 302 the punishment is ...")


def test_bm25_minmax_is_normalised():
    scores = retriever_mod._bm25_minmax("notice termination", [t for ts in DOCS.values() for t in ts])
    assert scores.min() >= 0.0 and scores.max() <= 1.0 and scores.max() == pytest.approx(1.0)


def test_retrieve_returns_real_chroma_ids(collection):
    chunks = retriever_mod.retrieve("terminate agreement notice", collection, None, None, "cpu", top_k=3)
    assert len({c.id for c in chunks}) == len(chunks) == 3
    assert all("::" in c.id for c in chunks)


def test_hybrid_scores_are_comparable(collection):
    chunks = retriever_mod.hybrid_retrieve("personal data erasure", collection, None, None, "cpu", top_k=3)
    assert chunks and all(-1.0 <= c.score <= 1.5 for c in chunks)
    assert chunks[0].metadata["source"] == "privacy.txt"


def test_empty_collection_returns_nothing():
    col = chromadb.EphemeralClient().get_or_create_collection("empty_t")
    assert retriever_mod.retrieve("anything", col, None, None, "cpu", top_k=5) == []


# ─────────────────────────── routing ─────────────────────────────────────────


def test_rewrite_loop_is_bounded():
    route = make_edges(make_settings(web_search_enabled=True))["route_from_grader"]
    assert route({"grader_decision": "NO", "loop_count": 0, "web_search_count": 0}) == "rewriter_node"
    assert route({"grader_decision": "NO", "loop_count": 2, "web_search_count": 0}) == "web_search_node"
    assert route({"grader_decision": "NO", "loop_count": 2, "web_search_count": 1}) == "generator_node"
    route_noweb = make_edges(make_settings(web_search_enabled=False))["route_from_grader"]
    assert route_noweb({"grader_decision": "NO", "loop_count": 2, "web_search_count": 0}) == "generator_node"


# ─────────────────────────── full graph ──────────────────────────────────────


class ScriptedProvider:
    """Mock that can force grader verdicts or fail on chosen tasks."""

    name = "scripted"

    def __init__(self, grader: str = "YES", fail_on: set | None = None):
        self.grader = grader
        self.fail_on = fail_on or set()
        self.calls: list[str] = []
        self._mock = MockProvider()

    def complete(self, messages, max_tokens, temperature, task=None):
        self.calls.append(task or "")
        if task in self.fail_on or "*" in self.fail_on:
            raise LLMError(f"forced failure on {task}")
        if task == "agent_grader":
            return self.grader
        return self._mock.complete(messages, max_tokens, temperature, task)


def _graph(config, collection):
    return create_agentic_rag_graph(config, collection, None, None, load_prompt_templates())


def test_graph_end_to_end_with_mock(config, collection):
    final = _graph(config, collection).invoke(build_initial_state("How can a party terminate the agreement?"))
    assert final["generation"].startswith(MOCK_PREFIX)
    assert final["llm_provider"] == "mock"
    assert final["retrieved_chunks"] and not final["error"]


def test_graph_terminates_when_grader_always_says_no(config, collection):
    provider = ScriptedProvider(grader="NO")
    set_provider(provider)
    final = _graph(config, collection).invoke(build_initial_state("How can a party terminate the agreement?"))
    assert final["loop_count"] == config.max_rewrite_loops
    assert provider.calls.count("agent_grader") == config.max_rewrite_loops + 1
    assert final["generation"]


def test_graph_reaches_end_when_llm_fails(config, collection):
    set_provider(ScriptedProvider(fail_on={"*"}))
    final = _graph(config, collection).invoke(build_initial_state("How can a party terminate the agreement?"))
    assert final["domain_check"] == "LEGAL"  # failure must not masquerade as OFF_TOPIC
    assert "failed" in final["generation"].lower()
    assert final["error"]


def test_request_params_reach_the_graph(config, collection):
    final = _graph(config, collection).invoke(
        build_initial_state("Summarise the data protection rules", template_name="summarize_statute", top_k=2)
    )
    assert final["template_name"] == "summarize_statute"
    assert final["top_k"] == 2


# ─────────────────────────── web safety ──────────────────────────────────────


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "http://127.0.0.1:8080/", "http://localhost/", "http://10.0.0.5/", "ftp://x.org"]
)
def test_web_fetch_rejects_non_public_urls(url):
    assert not is_public_http_url(url)


# ─────────────────────────── API ─────────────────────────────────────────────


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


# ─────────────────────────── ingestion ───────────────────────────────────────


def test_ingest_is_idempotent_and_removes_stale_chunks(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(ingest_mod, "load_embedding_model", lambda *a, **k: (None, None))
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    doc = corpus / "sub" / "a.txt"
    doc.write_text(" ".join(f"word{i}" for i in range(600)))
    cfg = make_settings(
        corpus_dir=corpus, vector_db_dir=tmp_path / "db", chroma_collection_name="ingest_t", embedding_model="x"
    )

    ingest_mod.run_ingest("fixed", 100, 10, config=cfg)
    col = retriever_mod.load_collection(cfg)
    first = col.count()
    assert first >= 5
    assert col.get(limit=1)["metadatas"][0]["source"] == "sub/a.txt"

    ingest_mod.run_ingest("fixed", 100, 10, config=cfg)  # unchanged → no duplicates
    assert col.count() == first

    doc.write_text(" ".join(f"word{i}" for i in range(150)))  # shorter file → stale chunks removed
    ingest_mod.run_ingest("fixed", 100, 10, config=cfg)
    assert 0 < col.count() < first

    doc.rename(corpus / "b.txt")  # renamed file → old source's chunks removed, new ones indexed
    ingest_mod.run_ingest("fixed", 100, 10, config=cfg)
    sources = {m["source"] for m in col.get(include=["metadatas"])["metadatas"]}
    assert sources == {"b.txt"}

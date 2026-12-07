"""Langfuse traces (obs/langfuse.py): the real SDK, exporting to memory instead of a server."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import pytest

pytest.importorskip("langfuse", reason="the langfuse extra is not installed: uv sync --extra langfuse")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from legal_rag.agent.graph import create_agentic_rag_graph, run_query
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.obs import langfuse, tracing
from tests.unit.fakes import EMB, make_settings
from tests.unit.test_stream import api_client

QUESTION = "Compare force majeure and frustration of purpose"  # comparison wording: the agent path


@pytest.fixture()
def traced():
    """Install a Langfuse observer whose spans land in memory. Returns (exporter, scores, make)."""
    exporter, scores = InMemorySpanExporter(), []

    def make(capture_io: bool = False, export_mask: bool = True) -> Any:
        cfg = make_settings(langfuse_base_url="http://127.0.0.1:9", langfuse_public_key=f"pk-{uuid.uuid4().hex}",
                            langfuse_secret_key="sk", langfuse_capture_io=capture_io)  # fmt: skip
        # A fresh public key per test: the SDK keeps one lf per key.
        extra = {} if export_mask else {"mask_otel_spans": None}
        lf = langfuse.build_client(cfg, span_exporter=exporter, tracer_provider=TracerProvider(), flush_at=1,
                                       **extra)  # fmt: skip
        lf.create_score = lambda **kw: scores.append(kw)  # scores go over HTTP, not OTel
        tracing.set_observer(langfuse.LangfuseObserver(lf, capture_io))
        return lf

    yield exporter, scores, make
    tracing.set_observer(None)


def _run(config: Any, collection: Any, trace: tracing.TraceInfo | None = None) -> dict[str, Any]:
    app = create_agentic_rag_graph(config, collection, EMB, load_prompt_templates())
    return run_query(app, build_initial_state(QUESTION), config, trace)


def _spans(exporter: InMemorySpanExporter, lf: Any) -> list[Any]:
    lf.flush()
    return list(exporter.get_finished_spans())


def _attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_one_trace_per_question_with_nodes_generations_tools_and_scores(traced, config, collection):
    exporter, scores, make = traced
    lf = make()
    info = tracing.TraceInfo(user_id="key:abc123", session_id="sess-1", tags=("api", "chat"),
                             metadata={"request_id": "req-1", "index": "legal--bge--1234abcd"})  # fmt: skip
    final = _run(config, collection, info)
    spans = _spans(exporter, lf)

    roots = [s for s in spans if s.parent is None]
    assert [s.name for s in roots] == ["rag.query"]
    root = roots[0]
    assert {s.context.trace_id for s in spans} == {root.context.trace_id}  # one trace
    by_type: dict[str, list[Any]] = {}
    for s in spans:
        by_type.setdefault(_attrs(s).get("langfuse.observation.type"), []).append(s)

    node_types = {s.name: t for t, group in by_type.items() for s in group if s.name.startswith("node.")}
    assert {
        "node.guard": "guardrail",
        "node.agent": "agent",
        "node.verify": "evaluator",
        "node.route": "span",
        "node.tools": "span",
        "node.answer": "span",
        "node.finalize": "span",
    }.items() <= node_types.items()
    gens = by_type["generation"]
    assert len(gens) == final["usage"]["llm_calls"]  # every LLM call is a generation
    for g in gens:
        a = _attrs(g)
        assert a["langfuse.observation.model.name"] == "mock"
        u = json.loads(a["langfuse.observation.usage_details"])
        assert u["total"] == u["input"] + u["output"] > 0
        assert json.loads(a["langfuse.observation.metadata.provider"]) == "mock"
    assert (
        sum(json.loads(_attrs(g)["langfuse.observation.usage_details"])["input"] for g in gens)
        == final["usage"]["prompt_tokens"]
    )
    tools = by_type["retriever"]  # look-ups are retrievers (agent/tools.py LOOKUP_TOOLS)
    assert [t.name for t in tools][:1] == ["search_corpus"]
    assert json.loads(_attrs(tools[0])["langfuse.observation.metadata.arg_names"]) == ["k", "query"]

    for s in spans:  # identity propagated to every observation
        a = _attrs(s)
        assert a["user.id"] == "key:abc123" and a["session.id"] == "sess-1"
        assert json.loads(a["langfuse.trace.metadata.index"]) == "legal--bge--1234abcd"
    meta = _attrs(root)
    assert json.loads(meta["langfuse.observation.metadata.path"]) == "agent"
    assert json.loads(meta["langfuse.observation.metadata.usage"])["llm_calls"] == final["usage"]["llm_calls"]
    assert {(s["name"], s["value"]) for s in scores} == {("verdict", final["verdict"]), ("budget_stopped", 0)}


def test_no_prompt_or_answer_text_leaves_by_default(traced, config, collection):
    exporter, _, make = traced
    lf = make(capture_io=False)
    final = _run(config, collection)
    # Second guard: even text passed explicitly is deleted at export.
    lf.start_observation(name="stray", input="SECRET-PROMPT", output="SECRET-ANSWER").end()
    dump = json.dumps([_attrs(s) for s in _spans(exporter, lf)], default=str)
    assert QUESTION not in dump and "force majeure" not in dump
    assert final["generation"][:40] not in dump
    assert "SECRET-PROMPT" not in dump and "SECRET-ANSWER" not in dump


def test_the_observer_itself_sends_no_text_even_without_the_export_mask(traced, config, collection):
    """Each guard holds on its own: here only the observer's, with the export-stage mask off."""
    exporter, _, make = traced
    lf = make(capture_io=False, export_mask=False)
    final = _run(config, collection)
    dump = json.dumps([_attrs(s) for s in _spans(exporter, lf)], default=str)
    assert "force majeure" not in dump and final["generation"][:40] not in dump
    assert "MOCK" not in dump  # no generation output either


def test_api_traces_carry_the_caller_and_the_request(traced, monkeypatch, collection, tmp_path):
    client = api_client(monkeypatch, collection, tmp_path)
    exporter, _, make = traced
    lf = make()
    r = client.post("/chat", json={"query": "How can a party terminate the agreement?"},
                    headers={"X-Request-ID": "req-trace-0001"})  # fmt: skip
    client.post("/chat/stream", json={"query": "How can a party terminate the agreement?"},
                headers={"X-Request-ID": "req-trace-0002"})  # fmt: skip
    roots = [s for s in _spans(exporter, lf) if s.parent is None]
    assert len(roots) == 2
    for root, req in zip(roots, ("req-trace-0001", "req-trace-0002"), strict=True):
        a = _attrs(root)
        assert a["user.id"] == "ip:testclient"  # the principal (auth off: the client address)
        assert json.loads(a["langfuse.trace.metadata.request_id"]) == req
    assert _attrs(roots[0])["session.id"] == r.json()["session_id"]
    assert r.json()["usage"]["by_model"]["mock:mock"]["calls"] == r.json()["usage"]["llm_calls"]


def test_text_is_sent_only_when_capture_is_on(traced, config, collection):
    exporter, _, make = traced
    lf = make(capture_io=True)
    _run(config, collection)
    dump = json.dumps([_attrs(s) for s in _spans(exporter, lf)], default=str)
    assert "force majeure" in dump  # the prompts are on the generations now


def test_a_failed_llm_call_is_an_error_generation(traced):
    from legal_rag.llm import meter

    exporter, _, make = traced
    lf = make()
    with pytest.raises(RuntimeError), meter.llm_call("groq", "m1", "complete", [("user", "q")], task="router"):
        raise RuntimeError("503")
    (gen,) = _spans(exporter, lf)
    a = _attrs(gen)
    assert gen.name == "router" and a["langfuse.observation.level"] == "ERROR"
    assert json.loads(a["langfuse.observation.metadata.outcome"]) == "error"


def test_off_without_configuration_and_warns_when_the_package_is_missing(monkeypatch, caplog):
    assert not make_settings().langfuse_enabled
    assert not make_settings(langfuse_base_url="http://x", langfuse_public_key="pk").langfuse_enabled  # no secret
    assert langfuse.make_observer(make_settings()) is None

    cfg = make_settings(langfuse_base_url="http://127.0.0.1:9", langfuse_public_key=f"pk-{uuid.uuid4().hex}",
                        langfuse_secret_key="sk")  # fmt: skip

    def missing(*a: Any, **k: Any) -> Any:
        raise ImportError("No module named 'langfuse'")

    monkeypatch.setattr(langfuse, "build_client", missing)
    with caplog.at_level(logging.WARNING):
        assert langfuse.make_observer(cfg) is None
    assert "not installed" in caplog.text
    monkeypatch.undo()

    obs = langfuse.make_observer(cfg)
    assert obs is not None and obs.backend == "langfuse"

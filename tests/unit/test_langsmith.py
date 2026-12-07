"""LangSmith traces (obs/langsmith.py): the real SDK client, recording what it would send.

The client's transport methods are replaced, nothing else: every payload is recorded after
the SDK has applied hide_inputs/hide_outputs, so the tests see exactly what would leave.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import langsmith
import pytest
from langsmith.utils import tracing_is_enabled

from legal_rag.agent.graph import create_agentic_rag_graph, run_query
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.obs import langsmith as ls_obs
from legal_rag.obs import tracing
from tests.unit.fakes import EMB, make_settings

QUESTION = "Compare force majeure and frustration of purpose"  # comparison wording: the agent path


class RecordingClient(langsmith.Client):
    """A LangSmith client that keeps every run and feedback payload instead of sending it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(auto_batch_tracing=False, **kwargs)
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.feedback: list[dict[str, Any]] = []

    def _create_run_non_batch(self, run_create: dict, **auth: Any) -> None:
        self.sent.append(("post", dict(run_create)))

    def _update_run_non_batch(self, run_update: dict, **auth: Any) -> None:
        self.sent.append(("patch", dict(run_update)))

    def create_feedback(self, **kwargs: Any) -> Any:  # type: ignore[override]
        self.feedback.append(kwargs)

    def create_project(self, project_name: str, **kwargs: Any) -> Any:  # type: ignore[override]
        from types import SimpleNamespace

        return SimpleNamespace(id="00000000-0000-0000-0000-0000000000aa", name=project_name)

    def runs(self) -> dict[str, dict[str, Any]]:
        """Each run's fields as finally known: the post, updated by its patches."""
        out: dict[str, dict[str, Any]] = {}
        for _, r in self.sent:
            out.setdefault(str(r["id"]), {}).update({k: v for k, v in r.items() if v is not None})
        return out


def _settings(capture_io: bool = False, **kw: Any) -> Any:
    return make_settings(langsmith_api_key="lsv2_test", langsmith_project="legal-rag-test",
                         langsmith_endpoint="http://127.0.0.1:9", langsmith_capture_io=capture_io, **kw)  # fmt: skip


@pytest.fixture()
def traced():
    """Install a LangSmith observer on a recording client with the app's masking settings.

    ``capture_io`` is the observer's rule; ``client_capture`` (default: the same) the client's."""

    def make(capture_io: bool = False, client_capture: bool | None = None) -> RecordingClient:
        cfg = _settings(capture_io if client_capture is None else client_capture)
        client = RecordingClient(**ls_obs.client_kwargs(cfg))
        tracing.set_observer(ls_obs.LangSmithObserver(client, "legal-rag-test", capture_io, "p-id"))
        return client

    yield make
    tracing.set_observer(None)


def _run(config: Any, collection: Any, trace: tracing.TraceInfo | None = None) -> dict[str, Any]:
    app = create_agentic_rag_graph(config, collection, EMB, load_prompt_templates())
    return run_query(app, build_initial_state(QUESTION), config, trace)


def test_one_trace_per_question_with_graph_nodes_llm_calls_tools_and_feedback(traced, config, collection):
    client = traced()
    info = tracing.TraceInfo(user_id="key:abc123", session_id="sess-1", tags=("api", "chat"),
                             metadata={"request_id": "req-1", "index": "legal--bge--1234abcd"})  # fmt: skip
    final = _run(config, collection, info)
    runs = list(client.runs().values())

    roots = [r for r in runs if not r.get("parent_run_id")]
    assert [r["name"] for r in roots] == ["rag.query"]
    root = roots[0]
    assert {r["trace_id"] for r in runs} == {root["id"]}  # one trace
    meta = root["extra"]["metadata"]
    assert meta["user_id"] == "key:abc123" and meta["session_id"] == "sess-1"
    assert meta["request_id"] == "req-1" and meta["index"] == "legal--bge--1234abcd"
    assert set(root["tags"]) >= {"api", "chat"}
    assert root["outputs"]["verdict"] == final["verdict"]
    assert root["outputs"]["usage"]["llm_calls"] == final["usage"]["llm_calls"]

    names = {r["name"] for r in runs if r["run_type"] == "chain"}
    assert {"LangGraph", "guard", "route", "agent", "tools", "answer", "finalize"} <= names  # LangGraph's own

    llm = [r for r in runs if r["run_type"] == "llm"]
    assert len(llm) == final["usage"]["llm_calls"]  # every LLM call is an llm run
    for r in llm:
        assert r["extra"]["metadata"]["ls_model_name"] == "mock" and r["extra"]["metadata"]["ls_provider"] == "mock"
        u = r["outputs"]["usage_metadata"]
        assert u["total_tokens"] == u["input_tokens"] + u["output_tokens"] > 0
        assert r["parent_run_id"] != root["id"]  # nested under its graph node
    assert sum(r["outputs"]["usage_metadata"]["input_tokens"] for r in llm) == final["usage"]["prompt_tokens"]

    tools = [r for r in runs if r["run_type"] == "tool"]
    assert tools[0]["name"] == "search_corpus"
    assert tools[0]["extra"]["metadata"]["arg_names"] == ["k", "query"]

    assert {(f["key"], f.get("value", f.get("score"))) for f in client.feedback} == {
        ("verdict", final["verdict"]), ("budget_stopped", 0)
    }  # fmt: skip
    assert all(f["trace_id"] == root["trace_id"] for f in client.feedback)  # batched, off the request path
    assert all(f["session_id"] == "p-id" for f in client.feedback)  # names its project


def test_no_question_prompt_or_answer_text_leaves_by_default(traced, config, collection):
    client = traced(capture_io=False)
    final = _run(config, collection)
    dump = json.dumps(client.sent, default=str)
    assert QUESTION not in dump and "force majeure" not in dump  # LangGraph's node state included
    assert final["generation"][:40] not in dump and "MOCK" not in dump


def test_the_client_mask_alone_keeps_text_out(traced, config, collection):
    """The observer here passes text (capture on); the client's mask (capture off) must still drop it."""
    client = traced(capture_io=True, client_capture=False)
    final = _run(config, collection)
    dump = json.dumps(client.sent, default=str)
    assert "force majeure" not in dump and final["generation"][:40] not in dump


def test_the_observer_itself_passes_no_text_on_its_own_runs(traced, config, collection):
    """The other guard alone: client mask off, observer capture off. LangGraph's node runs are the
    client mask's job, so only this observer's own runs (root, LLM calls, tools) are checked."""
    client = traced(capture_io=False, client_capture=True)
    final = _run(config, collection)
    own = [r for r in client.runs().values() if r["name"] == "rag.query" or r["run_type"] in ("llm", "tool")]
    assert len(own) > 2
    dump = json.dumps(own, default=str)
    assert "force majeure" not in dump and final["generation"][:40] not in dump and "MOCK" not in dump


def test_full_text_is_sent_when_capture_is_on(traced, config, collection):
    client = traced(capture_io=True)
    final = _run(config, collection)
    runs = client.runs()
    root = next(r for r in runs.values() if r["name"] == "rag.query")
    assert root["inputs"] == {"question": QUESTION}
    assert root["outputs"]["answer"] == final["generation"]
    llm = [r for r in runs.values() if r["run_type"] == "llm"]
    assert any("force majeure" in json.dumps(r["inputs"], default=str) for r in llm)  # the prompts
    assert all("output" in r["outputs"] for r in llm)
    tools = [r for r in runs.values() if r["run_type"] == "tool"]
    assert "query" in tools[0]["inputs"]


def test_a_failed_llm_call_is_an_error_run(traced, config, collection):
    from langsmith.run_helpers import trace, tracing_context

    from legal_rag.llm import meter

    client = traced()
    with (
        tracing_context(client=client, enabled=True, project_name="p"),
        trace("parent", client=client),
        pytest.raises(RuntimeError),
        meter.llm_call("groq", "m1", "complete", [("user", "q")], task="router"),
    ):
        raise RuntimeError("503")
    (run,) = [r for r in client.runs().values() if r["run_type"] == "llm"]
    assert run["name"] == "router" and run["error"] == "LLM call failed (error)"
    assert run["extra"]["metadata"]["outcome"] == "error"


def test_an_llm_call_outside_a_question_is_not_traced(traced):
    from legal_rag.llm import meter

    client = traced()
    with meter.llm_call("groq", "m1", "complete", [("user", "q")], task="chunker"):
        pass
    assert client.sent == []


def test_off_without_a_key_and_a_project_and_accepts_the_langchain_key_name(monkeypatch):
    monkeypatch.setattr(ls_obs, "build_client", lambda cfg: RecordingClient(**ls_obs.client_kwargs(cfg)))
    assert not make_settings().langsmith_enabled
    assert not make_settings(langsmith_api_key="lsv2_x").langsmith_enabled  # no project
    assert ls_obs.make_observer(make_settings()) is None
    monkeypatch.setenv("LANGCHAIN_API_KEY", "lsv2_from_env")
    monkeypatch.setenv("LANGSMITH_PROJECT", "p")
    from legal_rag.settings import Settings

    s = Settings(_env_file=None)
    assert s.langsmith_api_key.get_secret_value() == "lsv2_from_env" and s.langsmith_enabled
    obs = ls_obs.make_observer(_settings())
    assert obs is not None and obs.backend == "langsmith"


def test_stray_sdk_tracing_variables_cannot_turn_tracing_on(monkeypatch, caplog):
    from langsmith.utils import get_env_var

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    get_env_var.cache_clear()  # the SDK caches environment lookups; start as a fresh process would
    langsmith.configure(enabled=None)  # the environment decides
    try:
        assert tracing_is_enabled() is True  # the SDK alone would trace every graph run
        with caplog.at_level(logging.WARNING):
            assert ls_obs.make_observer(make_settings()) is None
        assert [getattr(r, "ignored", None) for r in caplog.records] == [["LANGCHAIN_TRACING_V2"]]
        assert tracing_is_enabled() is False
    finally:
        monkeypatch.delenv("LANGCHAIN_TRACING_V2")
        get_env_var.cache_clear()
        langsmith.configure(enabled=False)


def test_setup_installs_every_configured_backend(monkeypatch):
    monkeypatch.setattr(ls_obs, "build_client", lambda cfg: RecordingClient(**ls_obs.client_kwargs(cfg)))
    assert tracing.setup(make_settings()) == ()
    assert not tracing.observer().enabled
    try:
        assert tracing.setup(_settings()) == ("langsmith",)
        assert tracing.observer().backend == "langsmith"
    finally:
        tracing.set_observer(None)

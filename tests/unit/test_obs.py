"""Structured logs carry request context; node instrumentation; metrics."""

from __future__ import annotations

import json
import logging

from legal_rag.agent.graph import create_agentic_rag_graph, run_query
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.obs import metrics
from legal_rag.obs.logging import bind_request, configure_logging
from tests.unit.fakes import EMB


def test_json_logs_with_request_id_and_node_timings(tmp_path, config, collection):
    log = tmp_path / "app.log"
    configure_logging("INFO", "json", log)
    try:
        before = metrics.REQUESTS.labels("fast", "supported")._value.get()
        app = create_agentic_rag_graph(config, collection, EMB, load_prompt_templates())
        with bind_request(request_id="req-test-123"):
            run_query(app, build_initial_state("How can a party terminate the agreement?"), config)
        for h in logging.getLogger().handlers:
            h.flush()
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    finally:
        logging.getLogger().handlers.clear()

    nodes = [ln for ln in lines if ln.get("event") == "node finished"]
    assert {n["node"] for n in nodes} >= {"guard", "route", "fast_retrieve", "grade", "answer", "verify", "finalize"}
    assert all(n["request_id"] == "req-test-123" and "duration_ms" in n for n in nodes)
    done = next(ln for ln in lines if ln.get("event") == "query finished")
    assert done["path"] == "fast" and done["llm_calls"] >= 3 and done["request_id"] == "req-test-123"
    assert metrics.REQUESTS.labels("fast", "supported")._value.get() == before + 1


# ── tracing: several backends at once (obs/tracing.py) ───────────────────────


class _Recorder:
    """A trace backend that records which observer calls reached it."""

    def __init__(self, backend: str) -> None:
        self.backend, self.enabled, self.calls = backend, True, []

    def _ctx(self, kind: str, name: str):
        from contextlib import contextmanager

        rec = self

        class _H:
            def update(self, **m):
                rec.calls.append((f"{kind}.update", name))

            def finish(self, final):
                rec.calls.append(("finish", final.get("verdict")))

        @contextmanager
        def cm():
            rec.calls.append((kind, name))
            yield _H()

        return cm()

    def query(self, name, info=None, question=None):
        self.calls.append(("question", question))
        return self._ctx("query", name)

    def node(self, name, kind="span"):
        return self._ctx("node", f"{name}:{kind}")

    def tool(self, name, args, kind="tool"):
        return self._ctx("tool", f"{name}:{kind}")

    def generation(self, call):
        rec = self

        class _G:
            def end(self, c):
                rec.calls.append(("generation", c.task or c.kind))

        return _G()

    def flush(self):
        self.calls.append(("flush", None))


def test_every_backend_receives_every_observation(config, collection):
    from legal_rag.obs import tracing

    a, b = _Recorder("langfuse"), _Recorder("langsmith")
    fan = tracing.FanoutObserver([a, b])
    assert fan.backend == "langfuse+langsmith"
    tracing.set_observer(fan)
    try:
        app = create_agentic_rag_graph(config, collection, EMB, load_prompt_templates())
        final = run_query(app, build_initial_state("Compare force majeure and frustration of purpose"), config)
        tracing.shutdown()
    finally:
        tracing.set_observer(None)
    assert a.calls == b.calls  # same observations, same order
    kinds = {k for k, _ in a.calls}
    assert {"question", "query", "node", "tool", "generation", "finish", "flush"} <= kinds
    assert ("finish", final["verdict"]) in a.calls
    assert ("node", "guard:guardrail") in a.calls and ("tool", "search_corpus:retriever") in a.calls
    assert sum(k == "generation" for k, _ in a.calls) == final["usage"]["llm_calls"]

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

"""Holds loaded resources and runs queries for the API routes."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from legal_rag.agent.graph import create_agentic_rag_graph, run_query
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.llm.providers import get_provider
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.store import open_index
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class RAGService:
    """Holds the heavy resources and exposes one ``chat`` call for the API routes."""

    def __init__(self) -> None:
        self.config: Settings | None = None
        self.agent_app = None
        self.provider_name = ""
        self.collection_size = 0
        self.is_ready = False

    def initialize(self) -> None:
        logger.info("Initializing RAG Service...")
        self.config = get_settings()

        logger.info("Loading embedding model on %s...", self.config.device)
        embedder, collection = open_index(self.config)
        self.collection_size = collection.count()

        provider = get_provider(self.config)
        self.provider_name = provider.name

        templates = load_prompt_templates()
        self.agent_app = create_agentic_rag_graph(self.config, collection, embedder, templates)

        self.is_ready = True
        logger.info("RAG Service ready (LLM=%s, %d chunks indexed).", self.provider_name, self.collection_size)

    def chat(
        self,
        query: str,
        top_k: int | None = None,
        template_name: str = "default_qa",
        hybrid: bool = False,
        rerank: bool = False,
    ) -> dict[str, Any]:
        if not self.is_ready or self.agent_app is None:
            raise RuntimeError("RAG Service is not initialized yet.")

        # Don't write user questions to the log; a short hash is enough to correlate.
        qid = hashlib.sha256(query.encode("utf-8")).hexdigest()[:10]
        logger.info("Processing query %s (len=%d, top_k=%s, template=%s)", qid, len(query), top_k, template_name)

        t0 = time.time()
        initial_state = build_initial_state(
            query, template_name=template_name, top_k=top_k, hybrid=hybrid, rerank=rerank
        )
        assert self.config is not None
        final = run_query(self.agent_app, initial_state, self.config)
        latency = round(time.time() - t0, 2)
        logger.info(
            "Query %s: path=%s verdict=%s %ss llm_calls=%s",
            qid, final.get("path"), final.get("verdict"), latency, final["usage"]["llm_calls"],
        )  # fmt: skip
        return {
            "answer": final.get("generation") or "No answer generated.",
            "citations": final.get("citations", []),
            "path": final.get("path", ""),
            "route_reason": final.get("route_reason", ""),
            "verdict": final.get("verdict", ""),
            "tool_calls": [
                {"tool": e["tool"], "args": e["args"], "n_results": e["n_results"]} for e in final.get("tool_log", [])
            ],
            "latency": latency,
            "usage": final["usage"],
            "web_searches": final.get("web_search_count", 0),
            "llm_provider": final.get("llm_provider") or self.provider_name,
            "budget_note": final.get("budget_note") or None,
            "error": final.get("error") or None,
        }


rag_service = RAGService()

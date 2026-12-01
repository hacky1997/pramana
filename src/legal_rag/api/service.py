# Interface/rag_service.py
from __future__ import annotations

import hashlib
import time
from typing import Any

from legal_rag.agent.graph import create_agentic_rag_graph
from legal_rag.agent.state import build_initial_state
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.llm.providers import get_provider
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import load_embedding_model
from legal_rag.retrieval.search import load_collection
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

        collection = load_collection(self.config)
        self.collection_size = collection.count()

        logger.info("Loading embedding model on %s...", self.config.device)
        embed_model, embed_tokenizer = load_embedding_model(self.config.embedding_model, self.config.device)

        provider = get_provider(self.config)
        self.provider_name = provider.name

        templates = load_prompt_templates()
        self.agent_app = create_agentic_rag_graph(self.config, collection, embed_model, embed_tokenizer, templates)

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
        final_state = self.agent_app.invoke(initial_state)
        latency = round(time.time() - t0, 2)

        sources = [
            f"{c.metadata.get('source', 'unknown')} (chunk #{c.metadata.get('chunk_index', '?')})"
            for c in final_state.get("retrieved_chunks", [])
        ]
        logger.info("Query %s answered in %ss. Loops: %s", qid, latency, final_state.get("loop_count", 0))

        return {
            "answer": final_state.get("generation") or "No answer generated.",
            "sources": list(dict.fromkeys(sources)),
            "latency": latency,
            "loops": final_state.get("loop_count", 0),
            "web_searches": final_state.get("web_search_count", 0),
            "llm_provider": final_state.get("llm_provider") or self.provider_name,
            "error": final_state.get("error") or None,
        }


rag_service = RAGService()

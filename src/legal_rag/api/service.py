"""Holds loaded resources and runs queries for the API routes."""

from __future__ import annotations

import contextvars
import json
import queue
import secrets
import threading
import time
from collections.abc import Iterator
from typing import Any

from legal_rag.agent.graph import create_agentic_rag_graph, run_query, stream_query
from legal_rag.agent.state import build_initial_state
from legal_rag.api.schemas import ChatRequest
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.llm.providers import get_provider
from legal_rag.memory.store import MemoryManager
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.store import open_index
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def new_session_id() -> str:
    return secrets.token_urlsafe(18)  # 24 url-safe chars, unguessable


class RAGService:
    def __init__(self) -> None:
        self.config: Settings | None = None
        self.agent_app: Any = None
        self.collection: Any = None
        self.provider_name = ""
        self.embedding_model = ""
        self.is_ready = False

    def initialize(self) -> None:
        self.config = get_settings()
        if self.config.auto_ingest:
            from legal_rag.ingest.pipeline import CorpusMismatchError, run_ingest
            from legal_rag.retrieval.registry import IndexBusyError, IndexConfigError

            try:
                run_ingest(self.config, show_table=False)
            except (IndexConfigError, IndexBusyError, CorpusMismatchError) as exc:
                # The index on disk stays valid: serve it, and say why it was not updated.
                logger.warning("AUTO_INGEST skipped: %s", exc)
        embedder, self.collection = open_index(self.config)
        self.embedding_model = embedder.model_name
        self.provider_name = get_provider(self.config).name
        self.agent_app = create_agentic_rag_graph(self.config, self.collection, embedder, load_prompt_templates())
        self.is_ready = True
        logger.info(
            "service ready",
            extra={"llm_provider": self.provider_name, "index": self.collection.name,
                   "indexed_chunks": self.collection.count()},
        )  # fmt: skip

    @property
    def collection_size(self) -> int:
        return int(self.collection.count()) if self.collection is not None else 0

    def _memory(self, principal: str, session_id: str) -> MemoryManager | None:
        assert self.config is not None
        if not self.config.memory_enabled:
            return None
        # Scope memory to caller AND session: nothing one user says can reach another's context.
        return MemoryManager(
            db_path=str(self.config.memory_db_path),
            profile_id=f"api:{principal}:{session_id}",
            recent_turns=self.config.memory_recent_turns,
            max_facts=self.config.memory_max_facts,
            session_id=session_id,
        )

    def prepare(self, req: ChatRequest, principal: str) -> tuple[dict[str, Any], str, MemoryManager | None]:
        session_id = req.session_id or new_session_id()
        memory = self._memory(principal, session_id)
        state = build_initial_state(
            req.query,
            resolved_query=memory.resolve_query(req.query) if memory else None,
            template_name=req.template_name,
            top_k=req.top_k,
            hybrid=req.hybrid,
            rerank=req.rerank,
            memory_context=memory.build_context(req.query) if memory else "",
            chat_history=memory.history_text() if memory else "",
            session_id=session_id,
        )
        return state, session_id, memory

    @staticmethod
    def to_response(final: dict[str, Any], latency: float, request_id: str, session_id: str) -> dict[str, Any]:
        return {
            "answer": final.get("generation") or "No answer generated.",
            "citations": final.get("citations", []),
            "path": final.get("path", ""),
            "route_reason": final.get("route_reason", ""),
            "verdict": final.get("verdict", ""),
            "tool_calls": [
                {"tool": e["tool"], "args": e["args"], "n_results": e["n_results"]} for e in final.get("tool_log", [])
            ],
            "latency": round(latency, 2),
            "usage": final.get("usage", {}),
            "web_searches": final.get("web_search_count", 0),
            "llm_provider": final.get("llm_provider") or "",
            "budget_note": final.get("budget_note") or None,
            "error": final.get("error") or None,
            "request_id": request_id,
            "session_id": session_id,
        }

    @staticmethod
    def remember(memory: MemoryManager | None, query: str, final: dict[str, Any]) -> None:
        if memory is not None and final.get("generation"):
            memory.record_user_and_assistant_turn(user_text=query, assistant_text=str(final["generation"]))

    def chat(self, req: ChatRequest, principal: str, request_id: str) -> dict[str, Any]:
        if not self.is_ready or self.config is None:
            raise RuntimeError("RAG Service is not initialized yet.")
        state, session_id, memory = self.prepare(req, principal)
        t0 = time.perf_counter()
        final = run_query(self.agent_app, state, self.config)
        self.remember(memory, req.query, final)
        return self.to_response(final, time.perf_counter() - t0, request_id, session_id)

    def stream(self, req: ChatRequest, principal: str, request_id: str) -> Iterator[str]:
        """Server-sent events: step / token / reset … then one final (or error) event.

        The graph runs in its own thread with a *copied* context: the per-request
        budget scope and log context live in contextvars, which would be lost if the
        run hopped between the worker threads Starlette uses to iterate this generator.
        """
        if not self.is_ready or self.config is None:
            raise RuntimeError("RAG Service is not initialized yet.")
        config = self.config
        state, session_id, memory = self.prepare(req, principal)
        events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=1000)
        stop = threading.Event()

        def emit(kind: str, data: dict[str, Any]) -> None:
            if not stop.is_set():
                events.put((kind, data))

        def work() -> None:
            t0 = time.perf_counter()
            try:
                final = stream_query(self.agent_app, state, config, emit, cancelled=stop.is_set)
                self.remember(memory, req.query, final)
                emit("final", self.to_response(final, time.perf_counter() - t0, request_id, session_id))
            except Exception:
                logger.exception("stream run failed")
                emit("error", {"detail": "Internal error while answering the question.", "request_id": request_id})
            finally:
                events.put(None)

        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(work,), name=f"rag-{request_id[:8]}", daemon=True).start()
        try:
            yield _sse("meta", {"request_id": request_id, "session_id": session_id})
            while (item := events.get()) is not None:
                yield _sse(*item)
        finally:
            stop.set()  # client went away or stream finished: stop scheduling further graph steps

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        got = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        if not got["ids"]:
            return None
        meta = (got["metadatas"] or [{}])[0] or {}
        return {
            "chunk_id": chunk_id,
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", "?"),
            "text": (got["documents"] or [""])[0],
        }


rag_service = RAGService()

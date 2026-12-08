"""Holds loaded resources and runs queries for the API routes."""

from __future__ import annotations

import contextvars
import json
import queue
import secrets
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

from legal_rag.agent.graph import create_agentic_rag_graph, run_query, stream_query
from legal_rag.agent.state import build_initial_state
from legal_rag.api.schemas import ChatRequest
from legal_rag.llm.prompts import load_prompt_templates
from legal_rag.llm.providers import get_provider, use_provider
from legal_rag.memory.store import MemoryManager
from legal_rag.obs.logging import get_logger
from legal_rag.obs.tracing import TraceInfo
from legal_rag.retrieval.store import open_index
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def new_session_id() -> str:
    return secrets.token_urlsafe(18)  # 24 url-safe chars, unguessable


@dataclass(frozen=True)
class LoadedIndex:
    """Everything a request needs from one index version; swapped as a whole."""

    agent_app: Any
    collection: Any
    embedding_model: str
    index_name: str
    index_fp: str
    registry_mtime: float
    retriever: Any = None  # retrieval/retriever.py: Retriever, with the document catalogue


class RAGService:
    """Loaded resources. The active index can change while the server runs (`legal-rag index
    promote` / `rollback`, or an admin reload): each request checks the registry's mtime (one
    stat), and on a change a background thread loads the new version and swaps it in. Requests
    keep using the old one until then; each request uses one version from start to finish."""

    def __init__(self) -> None:
        self.config: Settings | None = None
        self.provider_name = ""
        self.is_ready = False
        self._loaded: LoadedIndex | None = None
        self._reload_lock = threading.Lock()
        self._failed_mtime = -1.0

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
        self.provider_name = get_provider(self.config).name
        self._loaded = self._load()
        self.is_ready = True
        logger.info(
            "service ready",
            extra={"llm_provider": self.provider_name, "index": self._loaded.index_name,
                   "indexed_chunks": self._loaded.collection.count()},
        )  # fmt: skip

    def _load(self) -> LoadedIndex:
        from legal_rag.retrieval.registry import IndexRegistry

        assert self.config is not None
        mtime = IndexRegistry(self.config.vector_db_dir).mtime()  # read first: a change during the load reloads again
        from legal_rag.retrieval.retriever import build_retriever

        embedder, collection = open_index(self.config)
        retriever = build_retriever(self.config, collection, embedder, persistent=True)
        graph = create_agentic_rag_graph(self.config, collection, embedder, load_prompt_templates(), retriever)
        fp = str((collection.metadata or {}).get("index_fp", ""))
        return LoadedIndex(graph, collection, embedder.model_name, collection.name, fp, mtime, retriever)

    def _swap(self) -> None:
        """Load the active version and swap it in; on failure keep serving the current one."""
        from legal_rag.retrieval.registry import IndexRegistry

        assert self.config is not None
        try:
            loaded = self._load()
        # Model download/load (OSError), missing or mismatched collection (RuntimeError), bad
        # registry (ValueError/KeyError): the server must keep answering with the index it has.
        except (OSError, RuntimeError, ValueError, KeyError):
            self._failed_mtime = IndexRegistry(self.config.vector_db_dir).mtime()
            logger.exception("Index reload failed; still serving %s",
                             self._loaded.index_name if self._loaded else None)  # fmt: skip
            return
        finally:
            self._reload_lock.release()
        previous = self._loaded.index_name if self._loaded else None
        self._loaded = loaded
        logger.info("Index switched", extra={"index": loaded.index_name, "previous_index": previous,
                                              "indexed_chunks": loaded.collection.count()})  # fmt: skip

    def reload(self, *, wait: bool = False) -> bool:
        """Start loading the active index version (``wait``: until it is swapped in).
        False if a reload is already running."""
        if not self._reload_lock.acquire(blocking=False):
            return False
        if wait:
            self._swap()
        else:
            threading.Thread(target=self._swap, name="index-reload", daemon=True).start()
        return True

    def current(self) -> LoadedIndex:
        """The index for this request; notices a promote/rollback made elsewhere."""
        from legal_rag.retrieval.registry import IndexRegistry

        if self._loaded is None or self.config is None:
            raise RuntimeError("RAG Service is not initialized yet.")
        registry = IndexRegistry(self.config.vector_db_dir)
        mtime = registry.mtime()
        if mtime != self._loaded.registry_mtime and mtime != self._failed_mtime:
            if registry.active() in (None, self._loaded.index_name):
                # Same version, other bookkeeping (chunk counts after an upload): nothing to load.
                self._loaded = replace(self._loaded, registry_mtime=mtime)
            else:
                self.reload()
        return self._loaded

    # Read-only views used by the routes.
    @property
    def collection(self) -> Any:
        return self._loaded.collection if self._loaded else None

    @property
    def agent_app(self) -> Any:
        return self._loaded.agent_app if self._loaded else None

    @property
    def embedding_model(self) -> str:
        return self._loaded.embedding_model if self._loaded else ""

    @property
    def index_name(self) -> str:
        return self._loaded.index_name if self._loaded else ""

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

    def trace(self, principal: str, session_id: str, request_id: str, kind: str) -> TraceInfo:
        """Trace identity: the caller's principal hash (never a key), the session, the request id
        (to find the trace from a log line) and the index version that answered."""
        return TraceInfo(user_id=principal, session_id=session_id, tags=("api", kind),
                         metadata={"request_id": request_id, "index": self.index_name})  # fmt: skip

    @staticmethod
    def remember(memory: MemoryManager | None, query: str, final: dict[str, Any]) -> None:
        if memory is not None and final.get("generation"):
            memory.record_user_and_assistant_turn(user_text=query, assistant_text=str(final["generation"]))

    def chat(self, req: ChatRequest, principal: str, request_id: str) -> dict[str, Any]:
        if not self.is_ready or self.config is None:
            raise RuntimeError("RAG Service is not initialized yet.")
        state, session_id, memory = self.prepare(req, principal)
        t0 = time.perf_counter()
        with use_provider(req.llm_provider, self.config):
            final = run_query(
                self.current().agent_app, state, self.config, self.trace(principal, session_id, request_id, "chat")
            )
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
        agent_app = self.current().agent_app  # one index version for the whole request
        state, session_id, memory = self.prepare(req, principal)
        events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=1000)
        stop = threading.Event()

        def emit(kind: str, data: dict[str, Any]) -> None:
            if not stop.is_set():
                events.put((kind, data))

        def work() -> None:
            t0 = time.perf_counter()
            try:
                with use_provider(req.llm_provider, config):
                    final = stream_query(agent_app, state, config, emit, cancelled=stop.is_set,
                                         trace=self.trace(principal, session_id, request_id, "stream"))  # fmt: skip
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

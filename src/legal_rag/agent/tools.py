"""
Tools for the research agent.

Every chunk a tool returns joins the run's evidence pool (``retrieved_chunks``)
and gets a short id ``c<n>`` (its 1-based position in the pool), so the model
refers to evidence with a few characters instead of 32-char hashes.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.lexical import LexicalIndex
from legal_rag.retrieval.retriever import Retriever
from legal_rag.retrieval.search import RetrievedChunk, hybrid_retrieve, score_chunks
from legal_rag.retrieval.store import scan
from legal_rag.settings import Settings
from legal_rag.web.search import web_search

logger = get_logger(__name__)

_TEXT_PER_CHUNK = 900

PROVISION_KINDS = ("section", "article", "rule", "regulation", "clause", "order")
# Tools that only look something up and change nothing (traced as retrievers).
LOOKUP_TOOLS = frozenset({"search_corpus", "lookup_provision", "read_chunk", "web_search"})


def tool_specs(config: Settings) -> list[dict[str, Any]]:
    web_enabled = config.web_search_enabled
    k_desc = f"results (default {config.agent_search_k})"
    specs: list[dict[str, Any]] = [
        _spec(
            "search_corpus",
            "Hybrid semantic + keyword search over the legal documents. Use for facts, doctrines, case details.",
            {
                "query": {"type": "string", "description": "a focused search query"},
                "k": {"type": "integer", "minimum": 1, "maximum": config.agent_search_max_k, "description": k_desc},
                "document": {
                    "type": "string",
                    "description": "optional: search only this document (its path as "
                    "shown in earlier results, e.g. legalbench/cuad/acme.txt)",
                },
            },
            ["query"],
        ),
        _spec(
            "lookup_provision",
            "Find chunks that cite a specific provision, e.g. number='420', kind='section', statute='IPC'.",
            {
                "number": {"type": "string", "description": "provision number, e.g. 420, 66C, 13(1)(ia)"},
                "kind": {"type": "string", "enum": list(PROVISION_KINDS)},
                "statute": {"type": "string", "description": "optional statute name or abbreviation to filter by"},
            },
            ["number"],
        ),
        _spec(
            "read_chunk",
            "Read a chunk already found (by id, e.g. 'c3') together with its neighbouring chunks.",
            {
                "id": {"type": "string"},
                "neighbors": {"type": "integer", "minimum": 0, "maximum": 2},
            },
            ["id"],
        ),
        _spec(
            "finish",
            "Stop researching. List the ids of chunks that support the answer (empty if none do).",
            {"evidence": {"type": "array", "items": {"type": "string"}}},
            ["evidence"],
        ),
    ]
    if web_enabled:
        specs.insert(
            3,
            _spec(
                "web_search",
                "Search the public web. Use only when the documents lack the answer. Results are less trusted.",
                {"query": {"type": "string"}},
                ["query"],
            ),
        )
    return specs


def _spec(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def short_id(pool: list[RetrievedChunk], chunk_id: str) -> str:
    for i, c in enumerate(pool, start=1):
        if c.id == chunk_id:
            return f"c{i}"
    raise KeyError(chunk_id)


def resolve_short_id(pool: list[RetrievedChunk], sid: str) -> RetrievedChunk | None:
    m = re.fullmatch(r"\s*c(\d+)\s*", sid)
    if not m or not 1 <= int(m.group(1)) <= len(pool):
        return None
    return pool[int(m.group(1)) - 1]


@dataclass
class ToolResult:
    text: str  # what the model sees
    pool: list[RetrievedChunk]  # updated evidence pool
    n_results: int = 0
    finished: bool = False
    evidence: list[str] = field(default_factory=list)
    error: str | None = None


class ProvisionIndex:
    """Chunks that cite a provision ("Section 420", "Article 21").

    With the lexical index (retrieval/lexical.py): a full-text query for the provision's words,
    then the exact citation pattern on those candidates - no corpus held in memory. Without one
    (an in-memory test index): a scan of every chunk, which is fine for a few hundred chunks.
    """

    def __init__(self, collection: Any, lexical: LexicalIndex | None = None, candidates: int = 200) -> None:
        self._collection = collection
        self._lexical = lexical
        self._candidates = candidates
        self._lock = threading.Lock()
        self._count = -1
        self._rows: list[RetrievedChunk] = []

    def _refresh(self) -> None:
        count = int(self._collection.count())
        if count == self._count:
            return
        self._rows = [
            RetrievedChunk(id=cid, text=doc or "", score=0.0, metadata=meta)
            for cid, doc, meta in scan(self._collection, ("documents", "metadatas"))
        ]
        self._count = count

    def find(
        self, number: str, kind: str = "section", statute: str | None = None, *, limit: int
    ) -> list[RetrievedChunk]:
        if self._lexical is not None:
            found = self._lexical.search(" ".join(filter(None, [kind, number, statute])), self._candidates)
            rows = [RetrievedChunk(id=h.chunk_id, text=h.text, score=0.0, metadata=h.metadata) for h in found]
        else:
            with self._lock:
                self._refresh()
                rows = list(self._rows)
        kind_re = {"section": r"(?:sections?|ss?\.|u/s)", "article": r"articles?"}.get(kind, rf"{kind}s?")
        num_re = rf"(?<![\w(]){re.escape(number.lower())}(?![\w])"
        clause_re = re.compile(rf"\b{kind_re}\b[^.;\n]{{0,80}}?{num_re}", re.I)
        hits: list[RetrievedChunk] = []
        for row in rows:
            text = row.text
            if not clause_re.search(text):
                continue
            if statute and statute.lower() not in text.lower():
                continue
            hits.append(row)
        return hits[:limit]


class ToolBox:
    def __init__(self, settings: Settings, retriever: Retriever) -> None:
        self.settings = settings
        self.retriever = retriever
        self.collection = retriever.collection
        self.embedder = retriever.embedder
        # With a lexical index, provisions are found by full-text search; without one (an in-memory
        # test index on the legacy retriever) by scanning the chunks.
        self.provisions = ProvisionIndex(self.collection, retriever.lexical, settings.provision_candidates)

    # ── helpers ────────────────────────────────────────────────────────────
    def _add(self, pool: list[RetrievedChunk], chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
        pool = list(pool)
        known = {c.id: i for i, c in enumerate(pool)}
        sids = []
        for c in chunks:
            if c.id not in known:
                pool.append(c)
                known[c.id] = len(pool) - 1
            sids.append(f"c{known[c.id] + 1}")
        return pool, sids

    @staticmethod
    def _render(chunks: list[RetrievedChunk], sids: list[str]) -> str:
        if not chunks:
            return "No results."
        blocks = []
        for c, sid in zip(chunks, sids, strict=True):
            src = c.metadata.get("source", "?")
            idx = c.metadata.get("chunk_index", "?")
            tag = " [WEB]" if c.metadata.get("source_type") == "web" else ""
            body = " ".join(c.text.split())[:_TEXT_PER_CHUNK]
            blocks.append(f"[{sid}] {src} #{idx}{tag}\n{body}")
        return "\n\n".join(blocks)

    # ── dispatch ───────────────────────────────────────────────────────────
    def run(self, name: str, args: dict[str, Any], pool: list[RetrievedChunk]) -> ToolResult:
        try:
            if name == "search_corpus":
                query = str(args.get("query", "")).strip()
                if not query:
                    return ToolResult("Error: 'query' is required.", pool, error="missing query")
                cfg = self.settings
                k = max(1, min(int(args.get("k") or cfg.agent_search_k), cfg.agent_search_max_k))
                document = str(args.get("document") or "").strip()
                sources = [document] if document else None
                if cfg.retriever == "scoped" or sources:
                    chunks = self.retriever.search(query, k, sources=sources, mode="scoped" if sources else None)
                else:
                    chunks = hybrid_retrieve(
                        query, self.collection, self.embedder, top_k=k, alpha=cfg.hybrid_alpha,
                        exact_boost=cfg.exact_ref_boost, candidates=cfg.candidate_pool(k),
                    )  # fmt: skip
                pool, sids = self._add(pool, chunks)
                return ToolResult(self._render(chunks, sids), pool, len(chunks))

            if name == "lookup_provision":
                number = str(args.get("number", "")).strip()
                if not number:
                    return ToolResult("Error: 'number' is required.", pool, error="missing number")
                kind = str(args.get("kind") or "section").lower()
                statute = str(args["statute"]).strip() if args.get("statute") else None
                chunks = self.provisions.find(number, kind, statute, limit=self.settings.provision_hits)
                if chunks:
                    q = " ".join(filter(None, [kind, number, statute or ""]))
                    chunks = score_chunks(
                        q, chunks, self.embedder,
                        alpha=self.settings.hybrid_alpha, exact_boost=self.settings.exact_ref_boost,
                    )  # fmt: skip
                pool, sids = self._add(pool, chunks)
                return ToolResult(self._render(chunks, sids), pool, len(chunks))

            if name == "read_chunk":
                target = resolve_short_id(pool, str(args.get("id", "")))
                if target is None:
                    return ToolResult(f"Error: unknown id {args.get('id')!r}.", pool, error="unknown id")
                n = max(0, min(int(args.get("neighbors", 1) or 0), 2))
                chunks = [target, *self._neighbors(target, n)]
                chunks.sort(key=lambda c: int(c.metadata.get("chunk_index", 0)))
                pool, sids = self._add(pool, chunks)
                return ToolResult(self._render(chunks, sids), pool, len(chunks))

            if name == "web_search":
                if not self.settings.web_search_enabled:
                    return ToolResult("Error: web search is disabled.", pool, error="web disabled")
                found, err = web_search(str(args.get("query", "")), self.settings)
                if found:
                    found = score_chunks(
                        str(args.get("query", "")), found, self.embedder,
                        alpha=self.settings.hybrid_alpha, exact_boost=self.settings.exact_ref_boost,
                    )  # fmt: skip
                pool, sids = self._add(pool, found)
                return ToolResult(self._render(found, sids), pool, len(found), error=err)

            if name == "finish":
                raw = args.get("evidence") or []
                ids = [str(x) for x in raw] if isinstance(raw, list) else []
                valid = [i for i in ids if resolve_short_id(pool, i) is not None]
                return ToolResult(f"Finished with {len(valid)} evidence chunks.", pool, finished=True, evidence=valid)

            return ToolResult(f"Error: unknown tool {name!r}.", pool, error=f"unknown tool {name}")
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            logger.error("Tool %s failed: %s", name, exc)
            return ToolResult(f"Error: tool failed ({type(exc).__name__}).", pool, error=f"{name}: {exc}")

    def _neighbors(self, chunk: RetrievedChunk, n: int) -> list[RetrievedChunk]:
        if n <= 0:
            return []
        idx = int(chunk.metadata.get("chunk_index", 0))
        wanted = [i for i in range(idx - n, idx + n + 1) if i != idx and i >= 0]
        got = self.collection.get(
            where={"$and": [{"source": chunk.metadata.get("source", "")}, {"chunk_index": {"$in": wanted}}]},
            include=["documents", "metadatas"],
        )
        return [
            RetrievedChunk(id=cid, text=doc or "", score=chunk.score * 0.9, metadata=dict(meta or {}))
            for cid, doc, meta in zip(got["ids"], got["documents"] or [], got["metadatas"] or [], strict=True)
        ]

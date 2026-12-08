"""
The retriever: one component, built once per index version, that every search goes through.

``RETRIEVER=legacy`` keeps the prototype's behaviour (dense top-N, BM25 blended over those N) for
A/B comparison. ``RETRIEVER=scoped`` (review findings F2, F3) does, per question:

1. **Document-type routing.** The question's embedding is compared with each document type's
   centroid (the mean of its documents' cards). If one type is clearly closest (margin
   ``DOC_ROUTE_MARGIN``), every list below is restricted to it - so a fact pattern about a crime
   is not answered from merger agreements. Otherwise nothing is restricted.
2. **Document resolution.** The documents the question most likely names: dense similarity to the
   document cards (title + opening text) fused with BM25 over titles and opening text.
3. **Candidates** from four lists, fused by reciprocal rank fusion: dense and BM25 over the whole
   (routed) corpus, and dense and BM25 within the top ``SCOPE_DOCS`` resolved documents. A question
   that names its contract gets passages from that contract; a question that names none still has
   the global lists.

Every list and decision is recorded in ``last_explain`` for the trace and for evaluation.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import Embedder
from legal_rag.retrieval.lexical import LexicalHit, LexicalIndex
from legal_rag.retrieval.search import RetrievedChunk, hybrid_retrieve, query_vector, reciprocal_rank_fusion
from legal_rag.settings import Settings

logger = get_logger(__name__)


@dataclass
class Explain:
    routed_type: str | None = None
    type_margin: float | None = None
    resolved: list[str] = field(default_factory=list)
    lists: dict[str, int] = field(default_factory=dict)
    statute_probability: float | None = None  # the classifier's confidence, when it ran


_CE: dict[str, Any] = {}
_CE_LOCK = threading.Lock()


def _cross_encoder(name: str, device: str) -> Any:
    with _CE_LOCK:
        if name not in _CE:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker %s on %s", name, device)
            _CE[name] = CrossEncoder(name, device=device, max_length=512)
        return _CE[name]


def build_retriever(config: Settings, collection: Any, embedder: Embedder, *, persistent: bool) -> Retriever:
    """The retriever for one index version. ``persistent``: keep the lexical sidecar next to the
    vector store (server, CLI, evals); otherwise it is built in memory, and only when the scoped
    retriever needs it (tests, ephemeral collections)."""
    from legal_rag.retrieval.lexical import open_lexical

    lexical = None
    if persistent or config.retriever == "scoped":
        lexical = open_lexical(config, collection, embedder, persistent=persistent)
    return Retriever(config, collection, embedder, lexical)


class Retriever:
    def __init__(self, config: Settings, collection: Any, embedder: Embedder, lexical: LexicalIndex | None) -> None:
        self.config = config
        self.collection = collection
        self.embedder = embedder
        self.lexical = lexical
        self._local = threading.local()
        self._fresh_lock = threading.Lock()

    def _ensure_fresh(self) -> None:
        """Rebuild the sidecar if the vector store changed without it (a writer in another process)."""
        if self.lexical is None:
            return
        n = int(self.collection.count())
        if self.lexical.count() == n:
            return
        from legal_rag.retrieval.store import scan

        with self._fresh_lock:
            if self.lexical.count() != n:
                logger.info("Lexical index out of step (%d vs %d chunks): rebuilding", self.lexical.count(), n)
                self.lexical.rebuild(scan(self.collection, ("documents", "metadatas")), self.embedder)

    @property
    def last_explain(self) -> Explain | None:
        return getattr(self._local, "explain", None)

    # ── public ────────────────────────────────────────────────────────────

    def search(
        self, query: str, top_k: int, *, doc_types: Sequence[str] | None = None,
        sources: Sequence[str] | None = None, mode: str | None = None,
    ) -> list[RetrievedChunk]:  # fmt: skip
        cfg = self.config
        mode = mode or cfg.retriever
        if mode == "legacy" or self.lexical is None:
            self._local.explain = Explain()
            return hybrid_retrieve(
                query, self.collection, self.embedder, top_k=top_k, alpha=cfg.hybrid_alpha,
                exact_boost=cfg.exact_ref_boost, candidates=cfg.candidate_pool(top_k),
            )  # fmt: skip
        self._ensure_fresh()
        explain = Explain()
        self._local.explain = explain
        n = cfg.candidate_pool(top_k)
        q = self.embedder.embed_query(query)
        types = list(doc_types) if doc_types else self._route(q, explain)
        lists: dict[str, list[RetrievedChunk]] = {}
        if sources:
            scope = list(sources)
        else:
            lists["dense"] = self._dense(q, n, doc_types=types)
            lists["lexical"] = self._lexical(query, n, doc_types=types)
            scope = self._resolve(query, q, types, explain)
            if cfg.statute_classifier:
                predicted = self._statute_sources(query, explain)
                lists["statutes"] = self._first_chunks(predicted)
                if cfg.statute_scope:
                    scope = list(dict.fromkeys(predicted + scope))
        if scope:
            lists["dense_scoped"] = self._dense(q, n, sources=scope)
            lists["lexical_scoped"] = self._lexical(query, n, sources=scope)
        explain.lists = {k: len(v) for k, v in lists.items()}
        fused = reciprocal_rank_fusion([v for v in lists.values() if v], cfg.fusion_k)
        if cfg.rerank_model:
            fused = self._rerank(query, fused[: max(cfg.rerank_candidates, top_k)])
        return fused[:top_k]

    def _rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Order candidates by a cross-encoder's relevance score (query and passage read together)."""
        model = _cross_encoder(str(self.config.rerank_model), self.config.device)
        scores = model.predict([(query, c.text) for c in chunks], batch_size=16, show_progress_bar=False)
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda p: -float(p[1]))
        out = []
        for i, (c, s) in enumerate(ranked, start=1):
            out.append(RetrievedChunk(id=c.id, text=c.text, score=float(s), metadata=c.metadata, rank=i,
                                      similarity=c.similarity))  # fmt: skip
        return out

    # ── steps ─────────────────────────────────────────────────────────────

    def _route(self, q: np.ndarray, explain: Explain) -> list[str] | None:
        """The one document type the question is clearly about, or None (search everything)."""
        if not self.config.route_doc_types or self.lexical is None:
            return None
        _, types, mat = self.lexical.cards()
        kinds = sorted({t for t in types if t})
        if len(kinds) < 2:
            return None
        cents = []
        for t in kinds:
            v = mat[[i for i, x in enumerate(types) if x == t]].mean(axis=0)
            cents.append(v / max(float(np.linalg.norm(v)), 1e-12))
        sims = np.stack(cents) @ q
        order = np.argsort(-sims)
        margin = float(sims[order[0]] - sims[order[1]])
        explain.type_margin = round(margin, 4)
        if margin >= self.config.doc_route_margin:
            explain.routed_type = kinds[int(order[0])]
            return [explain.routed_type]
        return None

    def _resolve(self, query: str, q: np.ndarray, types: list[str] | None, explain: Explain) -> list[str]:
        """The documents the question most likely names (dense cards + BM25 on titles, fused)."""
        k = self.config.scope_docs
        if k <= 0 or self.lexical is None:
            return []
        sources, dtypes, mat = self.lexical.cards()
        dense: list[str] = []
        if len(sources):
            sims = mat @ q
            order = [i for i in np.argsort(-sims) if not types or dtypes[i] in types]
            dense = [sources[i] for i in order[: self.config.resolve_pool]]
        lexical = self.lexical.find_documents(query, self.config.resolve_pool, doc_types=types)
        scores: dict[str, float] = {}
        for ranked in (dense, lexical):
            for rank, s in enumerate(ranked, start=1):
                scores[s] = scores.get(s, 0.0) + 1.0 / (self.config.fusion_k + rank)
        explain.resolved = sorted(scores, key=lambda s: -scores[s])[:k]
        return explain.resolved

    def _where(self, doc_types: Sequence[str] | None, sources: Sequence[str] | None) -> dict[str, Any] | None:
        if sources:
            return {"source": {"$in": list(sources)}}
        if doc_types:
            return {"doc_type": {"$in": list(doc_types)}}
        return None

    def _dense(
        self, q: np.ndarray, n: int, *, doc_types: Sequence[str] | None = None, sources: Sequence[str] | None = None
    ) -> list[RetrievedChunk]:
        return query_vector(self.collection, q, n, self._where(doc_types, sources))

    def _statute_sources(self, query: str, explain: Explain) -> list[str]:
        """The predicted sections' documents, most likely first, if the classifier is sure enough
        that the question describes facts it knows (retrieval/statutes.py); otherwise none."""
        from legal_rag.retrieval.statutes import load

        clf = load(self.config.statute_classifier_path)
        if clf is None:
            return []
        pred = clf.predict(query, self.config.statute_sections)
        explain.statute_probability = round(pred.top_probability, 4)
        return pred.sources if pred.top_probability >= self.config.statute_min_probability else []

    def _first_chunks(self, sources: list[str]) -> list[RetrievedChunk]:
        if not sources or self.lexical is None:
            return []
        hits = self.lexical.first_chunks(sources)
        return [RetrievedChunk(id=h.chunk_id, text=h.text, score=1.0 / i, metadata=h.metadata, rank=i)
                for i, h in enumerate(hits, start=1)]  # fmt: skip

    def _lexical(
        self, query: str, n: int, *, doc_types: Sequence[str] | None = None, sources: Sequence[str] | None = None
    ) -> list[RetrievedChunk]:
        assert self.lexical is not None
        hits: list[LexicalHit] = self.lexical.search(query, n, sources=sources, doc_types=doc_types)
        return [RetrievedChunk(id=h.chunk_id, text=h.text, score=h.score, metadata=h.metadata, rank=i)
                for i, h in enumerate(hits, start=1)]  # fmt: skip

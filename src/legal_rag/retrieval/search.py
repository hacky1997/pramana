"""
Retrieval: dense search in Chroma, BM25 blending, exact provision-reference boost.

Scoring model (all modes produce comparable scores in ~[0, 1]):
    score = alpha * semantic_similarity + (1 - alpha) * bm25_minmax + exact_ref_boost

* semantic_similarity = 1 - cosine distance from Chroma (collection uses cosine space)
* bm25_minmax         = BM25 over the candidate set, min-max normalised to [0, 1]
* exact_ref_boost     = applied once, only when the chunk contains a provision
                        the query names ("Section 30" does not match "Section 3")
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import Embedder

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]
    rank: int = 0
    # Raw semantic similarity, kept so re-ranking never blends an already-blended score.
    similarity: float | None = None


# ─────────────────────────── lexical helpers ─────────────────────────────────

_REF_RE = re.compile(r"\b(section|ipc|article|clause|rule)\s*(\d+[a-z]?)\b", re.I)


def _extract_legal_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def query_refs(query: str) -> list[tuple[str, str]]:
    return [(k.lower(), n.lower()) for k, n in _REF_RE.findall(query)]


def _contains_exact_legal_reference(query: str, text: str) -> bool:
    """True if ``text`` mentions a provision the query names, on word boundaries."""
    refs = query_refs(query)
    if not refs:
        return False
    t = text.lower()
    for kind, num in refs:
        kinds = "section|ipc" if kind in {"section", "ipc"} else kind
        if re.search(rf"\b(?:{kinds})\s*{re.escape(num)}\b", t):
            return True
    return False


def _bm25_minmax(query: str, texts: Sequence[str]) -> np.ndarray:
    """BM25 scores over ``texts``, min-max normalised to [0, 1]."""
    if not texts:
        return np.zeros(0)
    q = _extract_legal_tokens(query)
    docs = [_extract_legal_tokens(t) or [""] for t in texts]
    if not q:
        return np.zeros(len(texts))
    raw = np.asarray(BM25Okapi(docs).get_scores(q), dtype=float)
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 1e-12:
        return np.zeros(len(texts))
    return (raw - lo) / (hi - lo)


# ─────────────────────────── retrieval ───────────────────────────────────────


def retrieve(query: str, collection: Any, embedder: Embedder, *, top_k: int) -> list[RetrievedChunk]:
    """Pure embedding retrieval. ``score`` == semantic similarity."""
    total = collection.count()
    if total == 0 or top_k <= 0:
        return []

    query_embedding = embedder.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[RetrievedChunk] = []
    for idx, (cid, doc, meta, dist) in enumerate(
        zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0], strict=True)
    ):
        sim = 1.0 - float(dist)
        chunks.append(
            RetrievedChunk(id=cid, text=doc, score=sim, metadata=dict(meta or {}), rank=idx + 1, similarity=sim)
        )
    return chunks


def rerank_bm25(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    top_k: int,
    alpha: float,
    exact_boost: float,
) -> list[RetrievedChunk]:
    """Blend semantic similarity with normalised BM25 and an exact-reference boost."""
    if not chunks:
        return []
    bm25 = _bm25_minmax(query, [c.text for c in chunks])
    out: list[RetrievedChunk] = []
    for chunk, lex in zip(chunks, bm25, strict=True):
        sem = chunk.similarity if chunk.similarity is not None else chunk.score
        score = alpha * sem + (1.0 - alpha) * float(lex)
        if exact_boost and _contains_exact_legal_reference(query, chunk.text):
            score += exact_boost
        out.append(
            RetrievedChunk(
                id=chunk.id, text=chunk.text, score=score, metadata=chunk.metadata, rank=chunk.rank, similarity=sem
            )
        )
    out.sort(key=lambda x: x.score, reverse=True)
    for i, c in enumerate(out, start=1):
        c.rank = i
    return out[:top_k]


def reciprocal_rank_fusion(ranked_lists: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion. Kept for the experiments; scores are on the RRF scale.
    ``k=60`` is the constant from the original paper (Cormack et al., 2009), not a tuned knob."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank + 1)
            chunk_map.setdefault(chunk.id, chunk)
    fused = [
        RetrievedChunk(
            id=cid,
            text=chunk_map[cid].text,
            score=s,
            metadata=chunk_map[cid].metadata,
            rank=chunk_map[cid].rank,
            similarity=chunk_map[cid].similarity,
        )
        for cid, s in scores.items()
    ]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


def hybrid_retrieve(
    query: str,
    collection: Any,
    embedder: Embedder,
    *,
    top_k: int,
    alpha: float,
    exact_boost: float,
    candidates: int,
) -> list[RetrievedChunk]:
    """Semantic candidate generation (``candidates`` chunks), then a semantic+BM25 blend
    weighted by ``alpha``. Callers pass ``Settings.candidate_pool(top_k)``."""
    pool = retrieve(query, collection, embedder, top_k=max(candidates, top_k))
    return rerank_bm25(query, pool, top_k=top_k, alpha=alpha, exact_boost=exact_boost)


def score_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    embedder: Embedder,
    *,
    alpha: float,
    exact_boost: float,
) -> list[RetrievedChunk]:
    """Score external chunks (e.g. web pages) on the same scale as corpus chunks."""
    if not chunks:
        return []
    sims = embedder.embed_documents([c.text for c in chunks]) @ embedder.embed_query(query)  # unit vectors
    for c, s in zip(chunks, sims, strict=True):
        c.similarity = float(s)
    return rerank_bm25(query, chunks, top_k=len(chunks), alpha=alpha, exact_boost=exact_boost)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Convert retrieved chunks into prompt-ready context."""
    if not chunks:
        return "No relevant context retrieved."
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        chunk_idx = chunk.metadata.get("chunk_index", "?")
        lines.append(f"[Document {idx}] (Source: {source}, Chunk: {chunk_idx})\n{chunk.text}\n")
    return "\n".join(lines)

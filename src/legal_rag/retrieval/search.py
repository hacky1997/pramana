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

# A provision reference: kind (with the abbreviations practitioners write) and number - dotted
# clause numbering (4.2.1), letter suffixes (66C, 120-B), sub-clauses (13(1)(ia)) and Roman
# numerals (Article IV) kept whole, so "Section 4.2" never matches every Section 4.x (finding F7).
_REF_RE = re.compile(
    r"(?<![\w.])(sections?|sec\.|ss?\.|u/s|ipc|articles?|art\.|clauses?|rules?|regulations?|reg\.|§)\s*"
    r"(\d+(?:\.\d+)*(?:-?[a-z]{1,2})?(?:\([0-9a-z]{1,4}\))*|[ivxlc]{1,7}(?![\w]))",
    re.I,
)
_KIND = {"sec.": "section", "s.": "section", "ss.": "section", "u/s": "section", "§": "section",
         "ipc": "section", "art.": "article", "reg.": "regulation"}  # fmt: skip
_KIND_WORDS = {
    "section": r"sections?|sec\.|ss?\.|u/s|ipc|§",
    "article": r"articles?|art\.",
    "regulation": r"regulations?|reg\.",
}


def _extract_legal_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def query_refs(query: str) -> list[tuple[str, str]]:
    """Provisions a query names, as (kind, number): 'u/s 420' -> ('section', '420')."""
    out = []
    for k, n in _REF_RE.findall(query):
        kind = k.lower()
        kind = _KIND.get(kind, kind.rstrip("s") if kind.endswith(("sections", "articles", "clauses", "rules",
                                                                   "regulations")) else kind)  # fmt: skip
        out.append((kind, n.lower()))
    return out


def _contains_exact_legal_reference(query: str, text: str) -> bool:
    """True if ``text`` mentions a provision the query names, on word boundaries."""
    refs = query_refs(query)
    if not refs:
        return False
    t = text.lower()
    for kind, num in refs:
        kinds = _KIND_WORDS.get(kind, rf"{re.escape(kind)}s?")
        # The number ends where the reference does: "4.2" is not "4.21" or "4.2.1"; "420" is not "4201".
        if re.search(rf"(?<![\w.])(?:{kinds})\s*{re.escape(num)}(?![\w]|\.\d|\()", t):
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


def retrieve(
    query: str, collection: Any, embedder: Embedder, *, top_k: int, where: dict[str, Any] | None = None
) -> list[RetrievedChunk]:
    """Pure embedding retrieval. ``score`` == semantic similarity. ``where``: a Chroma metadata filter."""
    total = collection.count()
    if total == 0 or top_k <= 0:
        return []

    return query_vector(collection, embedder.embed_query(query), min(top_k, total), where)


def query_vector(collection: Any, vector: np.ndarray, n: int, where: dict[str, Any] | None) -> list[RetrievedChunk]:
    """The ``n`` chunks nearest ``vector``, ranked; ``score`` == semantic similarity."""
    res = collection.query(
        query_embeddings=[vector.tolist()], n_results=n, where=where, include=["documents", "metadatas", "distances"]
    )
    out = []
    for i, (cid, doc, meta, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True), start=1
    ):
        sim = 1.0 - float(dist)
        out.append(RetrievedChunk(id=cid, text=doc or "", score=sim, metadata=dict(meta or {}), rank=i,
                                  similarity=sim))  # fmt: skip
    return out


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


def reciprocal_rank_fusion(lists: Sequence[Sequence[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Reciprocal rank fusion (Cormack et al., 2009): score = sum of 1 / (k + rank); ``k=60`` is the
    paper's constant. A chunk found by several lists keeps its best-similarity copy; ranks are final."""
    scores: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for ranked in lists:
        for rank, c in enumerate(ranked, start=1):
            scores[c.id] = scores.get(c.id, 0.0) + 1.0 / (k + rank)
            if c.id not in best or (c.similarity or 0.0) > (best[c.id].similarity or 0.0):
                best[c.id] = c
    out = [
        RetrievedChunk(
            id=cid, text=best[cid].text, score=s, metadata=best[cid].metadata, similarity=best[cid].similarity
        )
        for cid, s in scores.items()
    ]
    out.sort(key=lambda c: c.score, reverse=True)
    for i, c in enumerate(out, start=1):
        c.rank = i
    return out


def hybrid_retrieve(
    query: str,
    collection: Any,
    embedder: Embedder,
    *,
    top_k: int,
    alpha: float,
    exact_boost: float,
    candidates: int,
    where: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """Semantic candidate generation (``candidates`` chunks), then a semantic+BM25 blend
    weighted by ``alpha``. Callers pass ``Settings.candidate_pool(top_k)``."""
    pool = retrieve(query, collection, embedder, top_k=max(candidates, top_k), where=where)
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

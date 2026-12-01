"""
retrieve/retriever.py
Improved retrieval pipeline for legal Agentic RAG.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

import utils
from ingest.generate_embeddings import embed_texts

logger = utils.get_logger(__name__)


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: Dict
    rank: int = 0


def load_collection(config):
    db_dir = config.get("CHROMA_DB_DIR") or config.get("VECTOR_DB_DIR")
    if not db_dir:
        raise KeyError("Missing CHROMA_DB_DIR / VECTOR_DB_DIR in config")

    client = chromadb.PersistentClient(path=db_dir)
    # client = chromadb.PersistentClient(path=config["CHROMA_DB_DIR"])

    try:
        collection = client.get_collection(config["CHROMA_COLLECTION_NAME"])
    except Exception:
        raise RuntimeError(
            f"Collection '{config['CHROMA_COLLECTION_NAME']}' not found. Run ingestion first."
        )

    return collection


def _cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _extract_legal_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def _contains_exact_legal_reference(query: str, text: str) -> bool:
    q = query.lower()
    t = text.lower()

    patterns = [
        r"section\s+\d+[a-z]?",
        r"ipc\s+\d+[a-z]?",
        r"article\s+\d+[a-z]?",
        r"clause\s+\d+[a-z]?",
        r"rule\s+\d+[a-z]?",
    ]

    query_refs = []
    for pat in patterns:
        query_refs.extend(re.findall(pat, q))

    if not query_refs:
        return False

    for ref in query_refs:
        if ref in t:
            return True

    return False


def retrieve(
    query: str,
    collection,
    embed_model,
    embed_tokenizer,
    device: str,
    top_k: int = 5,
) -> List[RetrievedChunk]:
    """
    Pure embedding retrieval.
    """

    query_embedding = embed_texts(
        [query],
        embed_model,
        embed_tokenizer,
        device,
    )[0]

    n_results = min(max(top_k, 1), collection.count())

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    chunks: List[RetrievedChunk] = []

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        similarity = 1.0 - float(dist)

        if _contains_exact_legal_reference(query, doc):
            similarity += 0.20

        chunks.append(
            RetrievedChunk(
                id=meta.get("chunk_id", f"chunk_{idx}"),
                text=doc,
                score=similarity,
                metadata=meta,
                rank=idx + 1,
            )
        )

    chunks.sort(key=lambda x: x.score, reverse=True)

    return chunks[:top_k]


def rerank_bm25(
    query: str,
    chunks: List[RetrievedChunk],
    top_k: int = 5,
) -> List[RetrievedChunk]:
    """
    BM25 reranking over retrieved chunks.
    """

    if not chunks:
        return []

    tokenized_docs = [
        _extract_legal_tokens(chunk.text)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_docs)

    query_tokens = _extract_legal_tokens(query)

    scores = bm25.get_scores(query_tokens)

    reranked = []

    for chunk, bm25_score in zip(chunks, scores):
        combined_score = (
            (0.70 * chunk.score)
            + (0.30 * float(bm25_score))
        )

        if _contains_exact_legal_reference(query, chunk.text):
            combined_score += 0.25

        reranked.append(
            RetrievedChunk(
                id=chunk.id,
                text=chunk.text,
                score=combined_score,
                metadata=chunk.metadata,
                rank=chunk.rank,
            )
        )

    reranked.sort(key=lambda x: x.score, reverse=True)

    return reranked[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievedChunk]],
    k: int = 60,
) -> List[RetrievedChunk]:
    """
    Reciprocal Rank Fusion (RRF)
    """

    scores = {}
    chunk_map = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            score = 1.0 / (k + rank + 1)

            if chunk.id not in scores:
                scores[chunk.id] = 0.0
                chunk_map[chunk.id] = chunk

            scores[chunk.id] += score

    fused = []

    for chunk_id, score in scores.items():
        chunk = chunk_map[chunk_id]

        fused.append(
            RetrievedChunk(
                id=chunk.id,
                text=chunk.text,
                score=score,
                metadata=chunk.metadata,
                rank=chunk.rank,
            )
        )

    fused.sort(key=lambda x: x.score, reverse=True)

    return fused


def hybrid_retrieve(
    query: str,
    collection,
    embed_model,
    embed_tokenizer,
    device: str,
    top_k: int = 5,
    alpha: float = 0.6,
) -> List[RetrievedChunk]:
    """
    Hybrid retrieval:
    1. semantic retrieval
    2. BM25 reranking
    3. exact legal boosting
    """

    semantic_candidates = retrieve(
        query=query,
        collection=collection,
        embed_model=embed_model,
        embed_tokenizer=embed_tokenizer,
        device=device,
        top_k=max(top_k * 3, 15),
    )

    bm25_ranked = rerank_bm25(
        query=query,
        chunks=semantic_candidates,
        top_k=max(top_k * 2, 10),
    )

    fused = reciprocal_rank_fusion(
        [semantic_candidates, bm25_ranked]
    )

    final_chunks = []

    for idx, chunk in enumerate(fused[:top_k]):
        score = chunk.score

        if _contains_exact_legal_reference(query, chunk.text):
            score += 0.35

        final_chunks.append(
            RetrievedChunk(
                id=chunk.id,
                text=chunk.text,
                score=score,
                metadata=chunk.metadata,
                rank=idx + 1,
            )
        )

    final_chunks.sort(key=lambda x: x.score, reverse=True)

    return final_chunks[:top_k]


def format_context(chunks: List[RetrievedChunk]) -> str:
    """
    Convert retrieved chunks into prompt-ready context.
    """

    if not chunks:
        return "No relevant context retrieved."

    lines = []

    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        chunk_idx = chunk.metadata.get("chunk_index", "?")

        lines.append(
            f"[Document {idx}] "
            f"(Source: {source}, Chunk: {chunk_idx})\n"
            f"{chunk.text}\n"
        )

    return "\n".join(lines)
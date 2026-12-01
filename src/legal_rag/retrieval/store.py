"""
Chroma vector store: one collection per embedding model.

Querying a collection with a different embedding model than it was built with
returns plausible-looking nonsense and raises no error. So each collection
records the model and dimension it was built with, and ``open_collection``
refuses a mismatch.
"""

from __future__ import annotations

import re
from typing import Any

import chromadb

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import Embedder
from legal_rag.settings import Settings

logger = get_logger(__name__)


class EmbeddingMismatchError(RuntimeError):
    """The collection was built with a different embedding model."""


def collection_name(base: str, model_name: str) -> str:
    """Chroma-safe name: '<base>--<model-slug>' (3-512 chars of [a-zA-Z0-9._-])."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip("-._").lower()
    return f"{base}--{slug}"[:512]


def open_collection(settings: Settings, embedder: Embedder) -> Any:
    """Open (or create) the collection for ``embedder``; verify it matches."""
    client = chromadb.PersistentClient(path=str(settings.vector_db_dir))
    name = collection_name(settings.chroma_collection_name, embedder.model_name)
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine", "embedding_model": embedder.model_name, "dim": embedder.dim},
    )
    meta = collection.metadata or {}
    if meta.get("embedding_model") != embedder.model_name or int(meta.get("dim", -1)) != embedder.dim:
        raise EmbeddingMismatchError(
            f"Collection '{name}' was built with {meta.get('embedding_model')!r} (dim {meta.get('dim')}), "
            f"not {embedder.model_name!r} (dim {embedder.dim}). Re-run `legal-rag ingest`."
        )
    if collection.count() == 0:
        logger.warning("Collection '%s' is empty. Run `legal-rag ingest` to index the corpus.", name)
    return collection


def open_index(settings: Settings) -> tuple[Embedder, Any]:
    """The embedder named in settings plus its matching collection."""
    from legal_rag.retrieval.embeddings import load_embedder

    embedder = load_embedder(settings.embedding_model, settings.device)
    return embedder, open_collection(settings, embedder)

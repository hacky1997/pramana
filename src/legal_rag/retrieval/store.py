"""
Chroma vector store: one collection per index version (retrieval/registry.py).

Querying a collection with a different embedding model than it was built with
returns plausible-looking nonsense and raises no error. So each collection
records the model and dimension it was built with, and ``open_collection``
refuses a mismatch.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import Any

import chromadb

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import Embedder
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class EmbeddingMismatchError(RuntimeError):
    """The collection was built with a different embedding model."""


class IndexMissingError(RuntimeError):
    """A registered index version's collection is not in the vector DB."""


def scan(
    collection: Any, include: Sequence[str] = ("metadatas",), page: int | None = None
) -> Iterator[tuple[str, str | None, dict[str, Any]]]:
    """Every row of a collection as (id, document, metadata), read a page at a time.

    The only way code here reads a whole collection: Chroma binds one SQL variable per row, so a
    single unbounded ``get()`` fails once the index is large (seen at 55k chunks)."""
    size = page or get_settings().scan_page_size
    offset = 0
    while True:
        got = collection.get(include=list(include), limit=size, offset=offset)
        ids = got["ids"]
        if not ids:
            return
        docs = got.get("documents") or [None] * len(ids)
        metas = got.get("metadatas") or [{}] * len(ids)
        for cid, doc, meta in zip(ids, docs, metas, strict=True):
            yield cid, doc, dict(meta or {})
        if len(ids) < size:
            return
        offset += size


def collection_name(base: str, model_name: str) -> str:
    """Chroma-safe name: '<base>--<model-slug>' (3-512 chars of [a-zA-Z0-9._-])."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip("-._").lower()
    return f"{base}--{slug}"[:512]


def open_collection(
    settings: Settings, embedder: Embedder, name: str | None = None, fingerprint: dict[str, Any] | None = None,
    *, create: bool = True,
) -> Any:  # fmt: skip
    """Open (or create) a collection for ``embedder``; verify it matches.

    ``name``/``fingerprint``: an index version (see retrieval/registry.py). Without them, the
    unversioned '<base>--<model>' collection (indexes built before versions existed, evals)."""
    import json

    from legal_rag.retrieval.registry import fingerprint_id

    client = chromadb.PersistentClient(path=str(settings.vector_db_dir))
    name = name or collection_name(settings.chroma_collection_name, embedder.model_name)
    metadata: dict[str, Any] = {"hnsw:space": "cosine", "embedding_model": embedder.model_name, "dim": embedder.dim}
    if fingerprint is not None:
        metadata.update(index_fp=fingerprint_id(fingerprint), index_fingerprint=json.dumps(fingerprint, sort_keys=True))
    if create:
        collection = client.get_or_create_collection(name=name, metadata=metadata)
    else:
        try:
            collection = client.get_collection(name=name)
        except (ValueError, chromadb.errors.NotFoundError) as exc:
            raise IndexMissingError(f"Index collection '{name}' is not in {settings.vector_db_dir}.") from exc
    meta = collection.metadata or {}
    if meta.get("embedding_model") != embedder.model_name or int(meta.get("dim", -1)) != embedder.dim:
        raise EmbeddingMismatchError(
            f"Collection '{name}' was built with {meta.get('embedding_model')!r} (dim {meta.get('dim')}), "
            f"not {embedder.model_name!r} (dim {embedder.dim}). Re-run `legal-rag ingest`."
        )
    if fingerprint is not None and meta.get("index_fp") not in (None, metadata["index_fp"]):
        raise EmbeddingMismatchError(
            f"Collection '{name}' has index fingerprint {meta.get('index_fp')}, not {metadata['index_fp']}."
        )
    if collection.count() == 0:
        logger.warning("Collection '%s' is empty. Run `legal-rag ingest` to index the corpus.", name)
    return collection


def resolve_index(settings: Settings, *, adopt: bool = True) -> tuple[str, dict[str, Any]] | None:
    """(name, fingerprint) of the active index version, or None if nothing is indexed yet.

    An index built before versions existed ('<base>--<model>', not empty) is adopted as the
    active version the first time, assuming it was built with the current chunking settings."""
    from legal_rag.retrieval.registry import IndexBusyError, IndexRegistry, index_fingerprint

    registry = IndexRegistry(settings.vector_db_dir)
    active = registry.active()
    if active:
        return active, dict(registry.get(active)["fingerprint"])
    if not adopt:
        return None
    legacy = collection_name(settings.chroma_collection_name, settings.embedding_model)
    try:
        collection = chromadb.PersistentClient(path=str(settings.vector_db_dir)).get_collection(name=legacy)
    except (ValueError, chromadb.errors.NotFoundError):
        return None
    if collection.count() == 0:
        return None
    fingerprint = index_fingerprint(settings)
    try:
        with registry.writer():
            if registry.active() is None:
                registry.add(legacy, fingerprint, status="ready", adopted=True, chunks=collection.count())
                registry.activate(legacy, note="adopted: built before index versions were recorded")
    except IndexBusyError:
        logger.info("Index registry busy; serving %s without recording it yet", legacy)
    return legacy, fingerprint


def open_version(settings: Settings, name: str, fingerprint: dict[str, Any]) -> tuple[Embedder, Any]:
    """The embedder a version was built with, and its collection."""
    from legal_rag.retrieval.embeddings import load_embedder

    embedder = load_embedder(fingerprint["embedding_model"], settings.device, fingerprint.get("model_revision") or None)
    return embedder, open_collection(settings, embedder, name, fingerprint, create=False)


def open_index(settings: Settings) -> tuple[Embedder, Any]:
    """The active index version and the embedder it was built with (not EMBEDDING_MODEL:
    switching models is a new version, built and then promoted). Nothing indexed yet: an
    empty version for the current settings, so a fresh clone still boots."""
    from legal_rag.retrieval.embeddings import load_embedder
    from legal_rag.retrieval.registry import index_fingerprint, version_name

    wanted = index_fingerprint(settings)
    resolved = resolve_index(settings)
    if resolved is None:
        embedder = load_embedder(settings.embedding_model, settings.device, settings.embedding_model_revision)
        return embedder, open_collection(settings, embedder, version_name(settings.chroma_collection_name, wanted),
                                         wanted)  # fmt: skip
    name, fingerprint = resolved
    if fingerprint != wanted:
        logger.warning(
            "Settings describe a different index (model %s, chunking %s/%s) than the active one, %s (model %s). "
            "Serving the active index; build and promote the new one to switch (`legal-rag index build`).",
            wanted["embedding_model"], wanted["chunking_strategy"], wanted["chunk_size"], name,
            fingerprint["embedding_model"],
        )  # fmt: skip
    return open_version(settings, name, fingerprint)

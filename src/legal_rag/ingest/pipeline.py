"""
Ingestion pipeline: read corpus files, chunk, embed, upsert into Chroma.

Idempotent: unchanged chunks are skipped by content hash; chunks left over from
an earlier, longer chunking of a file are deleted. Run via `legal-rag ingest`.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Metadata
from rich.console import Console
from rich.table import Table

from legal_rag.ingest.chunking import get_chunker
from legal_rag.ingest.readers import list_corpus_files, read_file
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import load_embedder
from legal_rag.retrieval.store import collection_name, open_collection
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)
console = Console()


class CorpusMismatchError(RuntimeError):
    """The index holds a different corpus; ingesting would delete it."""


def _corpus_tag(corpus_dir: Path) -> str:
    """How a chunk records its corpus: the configured path, normalised but not resolved, so
    the tag survives moving the repo (as chunk ids do)."""
    return Path(corpus_dir).as_posix()


def _check_same_corpus(collection: Any, corpus_tag: str, current_sources: set[str]) -> None:
    """Refuse to ingest into an index built from a different corpus.

    Ingest deletes every indexed chunk whose file is not in the current corpus, so pointing
    CORPUS_DIR at another corpus with the same VECTOR_DB_DIR would silently wipe the index.
    Chunks record their corpus (``corpus_dir``); chunks indexed before that field existed are
    judged by overlap - if none of their files is in the current corpus, it is a different one.
    """
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    if not metas:
        return
    tags = {str(m["corpus_dir"]) for m in metas if m and m.get("corpus_dir")}
    other = sorted(tags - {corpus_tag})
    legacy_sources = {str(m.get("source")) for m in metas if m and not m.get("corpus_dir")}
    legacy_disjoint = bool(legacy_sources) and not tags and not (legacy_sources & current_sources)
    if other or legacy_disjoint:
        built_from = repr(other[0]) if other else f"files like {sorted(legacy_sources)[0]!r}"
        raise CorpusMismatchError(
            f"The index in this VECTOR_DB_DIR was built from a different corpus ({built_from}), "
            f"not {corpus_tag!r}; ingesting would delete its {len(metas)} chunks. Use a separate "
            "VECTOR_DB_DIR for this corpus, or pass --force to replace the index."
        )


def compute_doc_id(filepath: str, chunk_index: int) -> str:
    """Stable chunk id. Callers pass a corpus-relative path so ids survive moving the repo."""
    raw = f"{filepath}::{chunk_index}"
    return hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def run_ingest(
    config: Settings | None = None,
    *,
    strategy: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    force: bool = False,
    show_table: bool = True,
) -> None:
    """Index the corpus. Chunking parameters default to the settings (one source of truth);
    the CLI passes explicit values only when the user overrides them."""
    if config is None:
        config = get_settings()
    strategy = strategy or config.chunking_strategy
    chunk_size = chunk_size or config.chunk_size
    overlap = config.chunk_overlap if overlap is None else overlap

    chunker = get_chunker(strategy)
    corpus_files = list_corpus_files(str(config.corpus_dir))
    if not corpus_files:
        logger.warning("No files found in corpus dir: %s", config.corpus_dir)
        return

    embedder = load_embedder(config.embedding_model, config.device)
    if force:
        name = collection_name(config.chroma_collection_name, embedder.model_name)
        logger.info("--force set: deleting and recreating collection '%s'", name)
        try:
            chromadb.PersistentClient(path=str(config.vector_db_dir)).delete_collection(name)
        except (ValueError, chromadb.errors.NotFoundError):
            logger.info("Collection did not exist; nothing to delete.")
    collection = open_collection(config, embedder)

    summary_rows = []

    corpus_root = Path(config.corpus_dir).resolve()
    corpus_tag = _corpus_tag(config.corpus_dir)
    current_sources = {Path(f).resolve().relative_to(corpus_root).as_posix() for f in corpus_files}
    if not force:
        _check_same_corpus(collection, corpus_tag, current_sources)

    try:
        for filepath in corpus_files:
            rel = Path(filepath).resolve().relative_to(corpus_root).as_posix()
            t0 = time.time()
            ingested = skipped = removed = 0

            try:
                text = read_file(filepath)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.error("Failed to read %s: %s", rel, exc)
                summary_rows.append((rel, 0, 0, 0, "READ ERROR"))
                continue

            chunks = chunker(text, chunk_size, overlap)
            if not chunks:
                logger.warning("No chunks produced for %s", rel)
                continue

            # Everything currently indexed for this file (one query, not one per chunk).
            existing = collection.get(where={"source": rel}, include=["metadatas"])
            pairs = list(zip(existing["ids"], existing["metadatas"] or [], strict=True))
            existing_hash = {cid: (meta or {}).get("content_hash") for cid, meta in pairs}
            existing_tag = {cid: (meta or {}).get("corpus_dir") for cid, meta in pairs}

            ids: list[str] = []
            texts: list[str] = []
            metas: list[Metadata] = []
            for i, chunk in enumerate(chunks):
                doc_id = compute_doc_id(rel, i)
                h = _content_hash(chunk)
                # A chunk indexed before chunks recorded their corpus is re-written once to add it.
                if not force and existing_hash.get(doc_id) == h and existing_tag.get(doc_id) == corpus_tag:
                    skipped += 1
                    continue
                ids.append(doc_id)
                texts.append(chunk)
                metas.append(
                    {
                        "source": rel,
                        "chunk_index": i,
                        "strategy": strategy,
                        "chunk_size": chunk_size,
                        "char_count": len(chunk),
                        "word_count": len(chunk.split()),
                        "content_hash": h,
                        "corpus_dir": corpus_tag,
                    }
                )

            # Chunks left over from an earlier, longer chunking of this file.
            current_ids = {compute_doc_id(rel, i) for i in range(len(chunks))}
            stale = [cid for cid in existing_hash if cid not in current_ids]
            if stale:
                collection.delete(ids=stale)
                removed = len(stale)

            if texts:
                embeddings = embedder.embed_documents(texts)
                collection.upsert(ids=ids, embeddings=embeddings.tolist(), documents=texts, metadatas=metas)
                ingested = len(texts)

            elapsed = round(time.time() - t0, 2)
            logger.info(
                "%s: ingested %d, skipped %d, removed %d stale in %.2fs", rel, ingested, skipped, removed, elapsed
            )
            summary_rows.append((rel, ingested, skipped, removed, f"{elapsed}s"))

    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user. Progress so far has been saved.")
        sys.exit(0)

    # Files that were deleted or renamed since the last run: drop all their chunks.
    indexed = collection.get(include=["metadatas"])
    orphans = [
        cid
        for cid, meta in zip(indexed["ids"], indexed["metadatas"] or [], strict=True)
        if (meta or {}).get("source") not in current_sources
    ]
    if orphans:
        collection.delete(ids=orphans)
        logger.info("Removed %d chunks from files no longer in the corpus", len(orphans))
        summary_rows.append(("(removed files)", 0, 0, len(orphans), "-"))

    if not show_table:
        return
    table = Table(title="Ingestion Summary", show_lines=True)
    for col in ["File", "Ingested", "Unchanged", "Stale removed", "Time"]:
        table.add_column(col)
    for row in summary_rows:
        table.add_row(*[str(x) for x in row])
    console.print(table)

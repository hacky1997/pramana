"""
Ingestion pipeline: read corpus files, chunk, embed, upsert into an index version.

Idempotent: a file whose bytes are unchanged is skipped without being read; within a
changed file, unchanged chunks are skipped by content hash, and chunks left over from an
earlier, longer chunking are deleted. Files gone from the corpus lose their chunks.

Writes go to one index version (retrieval/registry.py) under the writer lock: by default
the active one; a fresh install's first ingest creates and activates it. Settings that
describe a different index (another embedding model or chunking) are refused here: that is
a new version, built with `legal-rag index build` and switched with `index promote`.
Run via `legal-rag ingest`.
"""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Metadata
from rich.console import Console
from rich.table import Table

from legal_rag.ingest.chunking import align_chunks, get_chunker
from legal_rag.ingest.readers import list_corpus_files, read_source_text
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import load_embedder
from legal_rag.retrieval.lexical import open_lexical, sync_documents
from legal_rag.retrieval.registry import IndexConfigError, IndexRegistry, index_fingerprint, version_name
from legal_rag.retrieval.store import open_collection, resolve_index, scan
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)
console = Console()


class CorpusMismatchError(RuntimeError):
    """The index holds a different corpus; ingesting would delete it."""


def _corpus_identity(corpus_dir: Path) -> dict[str, str]:
    """How an index records its corpus: the path as configured (survives moving the repo,
    like chunk ids) and as resolved (matches the same folder written another way)."""
    return {"corpus_dir": Path(corpus_dir).as_posix(), "corpus_path": Path(corpus_dir).resolve().as_posix()}


def _check_same_corpus(collection: Any, identity: dict[str, str], current_sources: set[str]) -> None:
    """Refuse to ingest into an index built from a different corpus.

    Ingest deletes every indexed chunk whose file is not in the current corpus, so pointing
    CORPUS_DIR at another corpus with the same VECTOR_DB_DIR would silently wipe the index.
    The corpus is recorded in the collection's metadata (one lookup). An index built before
    that is judged once by its files: if none is in the current corpus, it is a different one.
    """
    meta = collection.metadata or {}
    if meta.get("corpus_dir") or meta.get("corpus_path"):
        if meta.get("corpus_dir") == identity["corpus_dir"] or meta.get("corpus_path") == identity["corpus_path"]:
            return
        built_from = repr(meta.get("corpus_path") or meta.get("corpus_dir"))
    else:
        if collection.count() == 0:
            return
        sources = {str(m.get("source")) for _, _, m in scan(collection) if m}
        if sources & current_sources:
            return
        built_from = f"files like {sorted(sources)[0]!r}"
    raise CorpusMismatchError(
        f"The index in this VECTOR_DB_DIR was built from a different corpus ({built_from}), "
        f"not {identity['corpus_dir']!r}; ingesting would delete its {collection.count()} chunks. Use a separate "
        "VECTOR_DB_DIR for this corpus, or pass --force to replace the index."
    )


def _record_corpus(collection: Any, identity: dict[str, str]) -> None:
    # Chroma refuses metadata that restates the distance function ("hnsw:*"); it is kept anyway.
    meta = {k: v for k, v in (collection.metadata or {}).items() if not k.startswith("hnsw:")}
    if all(meta.get(k) == v for k, v in identity.items()):
        return
    collection.modify(metadata={**meta, **identity})


def compute_doc_id(filepath: str, chunk_index: int) -> str:
    """Stable chunk id. Callers pass a corpus-relative path so ids survive moving the repo."""
    raw = f"{filepath}::{chunk_index}"
    return hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def _file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class FileResult:
    source: str
    ingested: int = 0
    skipped: int = 0
    removed: int = 0
    status: str = "ok"

    def row(self, elapsed: float) -> tuple[str, int, int, int, str]:
        return (self.source, self.ingested, self.skipped, self.removed, self.status if self.status != "ok" else
                f"{elapsed:.2f}s")  # fmt: skip


def doc_type_of(rel: str, doc_types: dict[str, str] | None = None) -> str:
    """The document type of a corpus-relative path: the longest DOC_TYPES prefix that matches,
    else the top-level folder ("" for a file at the corpus root)."""
    for prefix in sorted(doc_types or {}, key=len, reverse=True):
        if rel == prefix or rel.startswith(prefix.rstrip("/") + "/"):
            return (doc_types or {})[prefix]
    return rel.split("/", 1)[0] if "/" in rel else ""


def ingest_file(
    collection: Any, embedder: Any, path: str | Path, rel: str, *, strategy: str, chunk_size: int, overlap: int,
    force: bool = False, provenance: dict[str, str] | None = None, doc_types: dict[str, str] | None = None,
    write_batch: int = 1000,
) -> FileResult:  # fmt: skip
    """Index one file as ``rel`` (its corpus-relative path). Never raises for a bad file:
    a read failure is reported in the result and the file's existing chunks are kept.

    Each chunk is stored as the verbatim passage of the source text it covers, with its
    character span (``start_char``/``end_char``, -1 when it cannot be placed) and the
    document's type, so a citation points to an exact place in the document."""
    result = FileResult(rel)
    doc_hash = _file_hash(path)
    existing = collection.get(where={"source": rel}, include=["metadatas"])
    pairs = list(zip(existing["ids"], existing["metadatas"] or [], strict=True))
    if not force and pairs and all((m or {}).get("doc_hash") == doc_hash for _, m in pairs):
        result.skipped, result.status = len(pairs), "unchanged"
        return result  # same bytes, same index settings: nothing to read, chunk or embed

    try:
        text = read_source_text(str(path))
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Failed to read %s: %s", rel, exc)
        result.status = "READ ERROR"
        return result
    chunks = get_chunker(strategy)(text, chunk_size, overlap)
    if not chunks:
        logger.warning("No chunks produced for %s", rel)
        result.status = "NO TEXT"
        return result

    spans = align_chunks(text, chunks)
    existing_meta = {cid: dict(meta or {}) for cid, meta in pairs}
    extra = {"doc_hash": doc_hash, "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
             "doc_type": doc_type_of(rel, doc_types), **(provenance or {})}  # fmt: skip
    ids: list[str] = []
    texts: list[str] = []
    metas: list[Metadata] = []
    touch_ids: list[str] = []
    touch_metas: list[Metadata] = []
    embed_texts: list[str] = []
    for i, (chunk, span) in enumerate(zip(chunks, spans, strict=True)):
        stored = text[span[0] : span[1]] if span else chunk  # the verbatim passage when it can be placed
        start, end = span or (-1, -1)
        doc_id = compute_doc_id(rel, i)
        h = _content_hash(f"{start}:{end}:{stored}")
        old = existing_meta.get(doc_id)
        if not force and old is not None and old.get("content_hash") == h:
            result.skipped += 1
            if old.get("doc_hash") != doc_hash:  # unchanged chunk of a changed file: keep the skip key current
                touch_ids.append(doc_id)
                touch_metas.append({**old, "doc_hash": doc_hash})
            continue
        ids.append(doc_id)
        texts.append(stored)
        embed_texts.append(chunk)  # what the chunker produced: whitespace-normalised, same words
        metas.append({
            "source": rel, "chunk_index": i, "strategy": strategy, "chunk_size": chunk_size,
            "char_count": len(stored), "word_count": len(chunk.split()), "content_hash": h,
            "start_char": start, "end_char": end, **extra,
        })  # fmt: skip

    # Chunks left over from an earlier, longer chunking of this file.
    current_ids = {compute_doc_id(rel, i) for i in range(len(chunks))}
    stale = [cid for cid in existing_meta if cid not in current_ids]
    if stale:
        collection.delete(ids=stale)
        result.removed = len(stale)
    if touch_ids:
        collection.update(ids=touch_ids, metadatas=touch_metas)
    if texts:
        embeddings = embedder.embed_documents(embed_texts).tolist()
        for a in range(0, len(ids), write_batch):  # the vector store caps a single write
            b = a + write_batch
            collection.upsert(ids=ids[a:b], embeddings=embeddings[a:b], documents=texts[a:b], metadatas=metas[a:b])
        result.ingested = len(texts)
    return result


def delete_document(collection: Any, rel: str) -> int:
    """Remove every chunk of one document; returns how many."""
    ids = collection.get(where={"source": rel}, include=[])["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


@dataclass
class IngestReport:
    index: str
    rows: list[tuple[str, int, int, int, str]] = field(default_factory=list)
    activated: bool = False

    @property
    def failed(self) -> list[str]:
        return [r[0] for r in self.rows if r[4] in {"READ ERROR", "NO TEXT"}]


def _target(
    config: Settings, registry: IndexRegistry, index: str | None, requested: dict[str, Any]
) -> tuple[str, dict[str, Any], bool]:
    """(version name, its fingerprint, whether it is new and should become active)."""
    if index:
        version = registry.get(index)
        if requested != index_fingerprint(config) and requested != version["fingerprint"]:
            raise IndexConfigError(f"Index {index!r} was built with other chunking settings; drop the overrides.")
        return index, dict(version["fingerprint"]), False
    resolved = resolve_index(config)
    if resolved is None:  # first ingest: create the index and make it active
        return version_name(config.chroma_collection_name, requested), requested, True
    name, fingerprint = resolved
    if fingerprint != requested:
        changed = sorted(k for k in requested if requested[k] != fingerprint.get(k))
        raise IndexConfigError(
            f"These settings describe a different index than the active one ({name}): {', '.join(changed)} "
            "changed. Updating the live index in place would mix two kinds of vectors or chunks. Build the new "
            "index next to it with `legal-rag index build`, check it with `legal-rag index eval`, then switch "
            "with `legal-rag index promote`."
        )
    return name, fingerprint, False


def run_ingest(
    config: Settings | None = None,
    *,
    strategy: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    force: bool = False,
    show_table: bool = True,
    index: str | None = None,
    wait_s: float = 0.0,
) -> IngestReport | None:
    """Index the corpus into ``index`` (default: the active version). Chunking parameters
    default to the settings; the CLI passes explicit values only when the user overrides them.
    ``force``: rebuild that version from scratch (and allow a different corpus)."""
    if config is None:
        config = get_settings()
    corpus_files = list_corpus_files(str(config.corpus_dir))
    if not corpus_files:
        logger.warning("No files found in corpus dir: %s", config.corpus_dir)
        return None

    registry = IndexRegistry(config.vector_db_dir)
    requested = index_fingerprint(config, strategy=strategy, chunk_size=chunk_size, overlap=overlap)
    with registry.writer(wait_s):
        name, fingerprint, is_new = _target(config, registry, index, requested)
        report = _ingest_locked(config, registry, name, fingerprint, corpus_files, force=force)
        if is_new:
            registry.activate(name, note="first index")
            report.activated = True

    if show_table:
        table = Table(title=f"Ingestion Summary - {name}", show_lines=True)
        for col in ["File", "Ingested", "Unchanged", "Stale removed", "Time"]:
            table.add_column(col)
        for row in report.rows:
            table.add_row(*[str(x) for x in row])
        console.print(table)
    return report


def _ingest_locked(
    config: Settings, registry: IndexRegistry, name: str, fingerprint: dict[str, Any], corpus_files: list[str],
    *, force: bool,
) -> IngestReport:  # fmt: skip
    """Bring version ``name`` in line with the corpus. The caller holds the writer lock."""
    strategy = str(fingerprint["chunking_strategy"])
    chunk_size, overlap = int(fingerprint["chunk_size"]), int(fingerprint["chunk_overlap"])
    get_chunker(strategy)  # unknown strategy: fail before touching the index
    embedder = load_embedder(fingerprint["embedding_model"], config.device, fingerprint.get("model_revision") or None)
    if force:
        logger.info("--force set: deleting and recreating collection '%s'", name)
        try:
            chromadb.PersistentClient(path=str(config.vector_db_dir)).delete_collection(name)
        except (ValueError, chromadb.errors.NotFoundError):
            logger.info("Collection did not exist; nothing to delete.")
    collection = open_collection(config, embedder, name, fingerprint)
    if name not in registry.load()["versions"]:
        registry.add(name, fingerprint, status="building")

    report = IngestReport(name)
    corpus_root = Path(config.corpus_dir).resolve()
    identity = _corpus_identity(config.corpus_dir)
    current_sources = {Path(f).resolve().relative_to(corpus_root).as_posix() for f in corpus_files}
    if not force:
        _check_same_corpus(collection, identity, current_sources)
    _record_corpus(collection, identity)

    changed: set[str] = set()
    try:
        for filepath in corpus_files:
            rel = Path(filepath).resolve().relative_to(corpus_root).as_posix()
            t0 = time.time()
            res = ingest_file(collection, embedder, filepath, rel, strategy=strategy, chunk_size=chunk_size,
                              overlap=overlap, force=force, doc_types=config.doc_types,
                              write_batch=config.ingest_write_batch)  # fmt: skip
            elapsed = time.time() - t0
            if res.ingested or res.removed:
                changed.add(rel)
            if res.status != "unchanged":
                logger.info("%s: ingested %d, skipped %d, removed %d stale in %.2fs", rel, res.ingested,
                            res.skipped, res.removed, elapsed)  # fmt: skip
            report.rows.append(res.row(elapsed))
    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user. Progress so far has been saved.")
        sys.exit(0)

    # Files that were deleted or renamed since the last run: drop all their chunks.
    orphan_rows = [(cid, str(meta.get("source"))) for cid, _, meta in scan(collection)
                   if meta.get("source") not in current_sources]  # fmt: skip
    orphans = [cid for cid, _ in orphan_rows]
    changed |= {src for _, src in orphan_rows}
    if orphans:
        collection.delete(ids=orphans)
        logger.info("Removed %d chunks from files no longer in the corpus", len(orphans))
        report.rows.append(("(removed files)", 0, 0, len(orphans), "-"))

    # The lexical sidecar follows the vector store: changed documents re-synced, and a missing or
    # out-of-step sidecar rebuilt.
    lexical = open_lexical(config, collection, embedder)
    sync_documents(lexical, collection, sorted(changed), embedder)
    lexical.close()

    status = registry.get(name)["status"]
    registry.update(
        name, status="ready" if status == "building" else status, chunks=collection.count(),
        docs=len(current_sources), last_ingest_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )  # fmt: skip
    return report

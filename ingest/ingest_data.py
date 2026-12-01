"""
ingest/ingest_data.py - Data ingestion pipeline.

Reads corpus files, chunks them, embeds each chunk, and upserts into ChromaDB.

Inputs:  Files in CORPUS_DIR, chunking strategy and parameters via CLI args.
Outputs: Populated ChromaDB collection at VECTOR_DB_DIR.

Run:  python -m ingest.ingest_data [--strategy recursive] [--chunk-size 256] [--overlap 32] [--force]
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import chromadb
from rich.console import Console
from rich.table import Table

import utils
from ingest.chunking import get_chunker
from ingest.generate_embeddings import embed_texts, load_embedding_model

logger = utils.get_logger(__name__)
console = Console()


def compute_doc_id(filepath: str, chunk_index: int) -> str:
    """Stable chunk id. Callers pass a corpus-relative path so ids survive moving the repo."""
    raw = f"{filepath}::{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def run_ingest(
    strategy: str = "recursive",
    chunk_size: int = 256,
    overlap: int = 32,
    force: bool = False,
    config: dict = None,
):
    if config is None:
        config = utils.load_env()
    utils.ensure_dirs(config)

    chunker = get_chunker(strategy)
    corpus_files = utils.list_corpus_files(config["CORPUS_DIR"])
    if not corpus_files:
        logger.warning("No files found in corpus dir: %s", config["CORPUS_DIR"])
        return

    client = chromadb.PersistentClient(path=config["VECTOR_DB_DIR"])

    if force:
        logger.info("--force set: deleting and recreating collection '%s'", config["CHROMA_COLLECTION_NAME"])
        try:
            client.delete_collection(config["CHROMA_COLLECTION_NAME"])
        except (ValueError, chromadb.errors.NotFoundError):
            logger.info("Collection did not exist; nothing to delete.")

    collection = client.get_or_create_collection(
        name=config["CHROMA_COLLECTION_NAME"],
        metadata={"hnsw:space": "cosine"},
    )

    embed_model, embed_tokenizer = load_embedding_model(
        config["EMBEDDING_MODEL"], config["DEVICE"]
    )

    summary_rows = []

    corpus_root = Path(config["CORPUS_DIR"]).resolve()

    try:
        for filepath in corpus_files:
            rel = Path(filepath).resolve().relative_to(corpus_root).as_posix()
            t0 = time.time()
            ingested = skipped = removed = 0

            try:
                text = utils.read_file(filepath)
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
            existing_hash = {
                cid: (meta or {}).get("content_hash") for cid, meta in zip(existing["ids"], existing["metadatas"])
            }

            ids, texts, metas = [], [], []
            for i, chunk in enumerate(chunks):
                doc_id = compute_doc_id(rel, i)
                h = _content_hash(chunk)
                if not force and existing_hash.get(doc_id) == h:
                    skipped += 1
                    continue
                ids.append(doc_id)
                texts.append(chunk)
                metas.append({
                    "source": rel,
                    "chunk_index": i,
                    "strategy": strategy,
                    "chunk_size": chunk_size,
                    "char_count": len(chunk),
                    "word_count": len(chunk.split()),
                    "content_hash": h,
                })

            # Chunks left over from an earlier, longer chunking of this file.
            current_ids = {compute_doc_id(rel, i) for i in range(len(chunks))}
            stale = [cid for cid in existing_hash if cid not in current_ids]
            if stale:
                collection.delete(ids=stale)
                removed = len(stale)

            if texts:
                embeddings = embed_texts(texts, embed_model, embed_tokenizer, config["DEVICE"])
                collection.upsert(ids=ids, embeddings=embeddings.tolist(), documents=texts, metadatas=metas)
                ingested = len(texts)

            elapsed = round(time.time() - t0, 2)
            logger.info("%s: ingested %d, skipped %d, removed %d stale in %.2fs",
                        rel, ingested, skipped, removed, elapsed)
            summary_rows.append((rel, ingested, skipped, removed, f"{elapsed}s"))

    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user. Progress so far has been saved.")
        sys.exit(0)

    table = Table(title="Ingestion Summary", show_lines=True)
    for col in ["File", "Ingested", "Unchanged", "Stale removed", "Time"]:
        table.add_column(col)
    for row in summary_rows:
        table.add_row(*[str(x) for x in row])
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="Ingest corpus into ChromaDB")
    parser.add_argument("--strategy",   default="recursive", choices=["fixed","recursive","sentence","semantic","page_aware","llm_boundary"])
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--overlap",    type=int, default=32)
    parser.add_argument("--force",      action="store_true")
    args = parser.parse_args()
    run_ingest(args.strategy, args.chunk_size, args.overlap, args.force)


if __name__ == "__main__":
    main()
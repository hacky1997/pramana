"""
ingest/ingest_data.py - Data ingestion pipeline.

Reads corpus files, chunks them, embeds each chunk, and upserts into ChromaDB.

Inputs:  Files in CORPUS_DIR, chunking strategy and parameters via CLI args.
Outputs: Populated ChromaDB collection at VECTOR_DB_DIR.

Run:  python -m ingest.ingest_data [--strategy recursive] [--chunk-size 256] [--overlap 32] [--force]
"""

import argparse
import hashlib
import logging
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
    raw = f"{filepath}::{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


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
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=config["CHROMA_COLLECTION_NAME"],
        metadata={"hnsw:space": "cosine"},
    )

    embed_model, embed_tokenizer = load_embedding_model(
        config["EMBEDDING_MODEL"], config["DEVICE"]
    )

    summary_rows = []

    try:
        for filepath in corpus_files:
            fname = Path(filepath).name
            t0 = time.time()
            ingested = skipped = 0

            try:
                text = utils.read_file(filepath)
            except Exception as exc:
                logger.error("Failed to read %s: %s", fname, exc)
                summary_rows.append((fname, 0, 0, "READ ERROR"))
                continue

            chunks = chunker(text, chunk_size, overlap)
            if not chunks:
                logger.warning("No chunks produced for %s", fname)
                continue

            ids_to_upsert, texts_to_upsert, metas_to_upsert = [], [], []

            for i, chunk in enumerate(chunks):
                doc_id = compute_doc_id(filepath, i)
                existing = collection.get(ids=[doc_id])
                if existing["ids"] and not force:
                    skipped += 1
                    continue
                ids_to_upsert.append(doc_id)
                texts_to_upsert.append(chunk)
                metas_to_upsert.append({
                    "source": fname,
                    "chunk_index": i,
                    "strategy": strategy,
                    "chunk_size": chunk_size,
                    "char_count": len(chunk),
                    "word_count": len(chunk.split()),
                })

            if texts_to_upsert:
                embeddings = embed_texts(
                    texts_to_upsert, embed_model, embed_tokenizer, config["DEVICE"]
                )
                collection.upsert(
                    ids=ids_to_upsert,
                    embeddings=embeddings.tolist(),
                    documents=texts_to_upsert,
                    metadatas=metas_to_upsert,
                )
                ingested = len(texts_to_upsert)

            elapsed = round(time.time() - t0, 2)
            logger.info("Ingested %d, skipped %d chunks from %s in %.2fs", ingested, skipped, fname, elapsed)
            summary_rows.append((fname, ingested, skipped, f"{elapsed}s"))

    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user. Progress so far has been saved.")
        sys.exit(0)

    table = Table(title="Ingestion Summary", show_lines=True)
    for col in ["File", "Chunks Ingested", "Chunks Skipped", "Time"]:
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
"""
Experiments/select_best_chunk_size.py - Evaluate chunk sizes 50-500 for retrieval quality.

Tests 13 chunk sizes with the recursive strategy and ranks them by a composite score.

Run: python -m Experiments.select_best_chunk_size [--skip-generation] [--queries-file path.json]
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

import chromadb
import numpy as np
import pandas as pd
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils
from ingest.chunking import get_chunker
from ingest.generate_embeddings import embed_texts, embed_query, load_embedding_model

logger = utils.get_logger(__name__)
console = Console()

CHUNK_SIZES = [50, 80, 110, 150, 180, 216, 252, 280, 312, 350, 400, 450, 500]

EVAL_QUERIES = [
    "What are the grounds for contract termination?",
    "What constitutes a breach of confidentiality agreement?",
    "How is liability limited under the indemnification clause?",
    "What notice period is required before terminating the agreement?",
    "Under which jurisdiction is this agreement governed?",
    "What are the obligations of the contractor under this agreement?",
    "How are disputes resolved between the parties?",
    "What are the payment terms and invoice conditions?",
]


def compute_doc_id(filepath: str, chunk_index: int) -> str:
    return hashlib.md5(f"{filepath}::{chunk_index}".encode()).hexdigest()


def jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def build_temp_collection(
    corpus_files: List[str],
    chunk_size: int,
    overlap: int,
    collection_name: str,
    embed_model,
    embed_tokenizer,
    config: dict,
    client: chromadb.PersistentClient,
    strategy = "recursive"
) -> chromadb.Collection:
    """Chunk, embed, and store corpus into a temporary ChromaDB collection."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )
    chunker = get_chunker(strategy)

    for filepath in corpus_files:
        try:
            text = utils.read_file(filepath)
        except Exception as exc:
            logger.warning("Skipping %s: %s", filepath, exc)
            continue

        chunks = chunker(text, chunk_size, overlap)
        if not chunks:
            continue

        ids = [compute_doc_id(filepath, i) for i in range(len(chunks))]
        metas = [{"source": Path(filepath).name, "chunk_index": i} for i in range(len(chunks))]
        embeddings = embed_texts(chunks, embed_model, embed_tokenizer, config["DEVICE"], batch_size=16)
        collection.upsert(ids=ids, embeddings=embeddings.tolist(), documents=chunks, metadatas=metas)

    return collection


def evaluate_chunk_size(
    chunk_size: int,
    corpus_files: List[str],
    embed_model,
    embed_tokenizer,
    config: dict,
    client: chromadb.PersistentClient,
    queries: List[str],
    skip_generation: bool,
    strategy,
    gen_model=None,
    gen_tokenizer=None,
    templates=None,
) -> dict:
    """Run all eval queries for one chunk_size and return averaged metrics."""
    overlap = max(1, chunk_size // 8)
    collection_name = f"eval_chunksize_{chunk_size}"

    collection = build_temp_collection(
        corpus_files, chunk_size, overlap, collection_name,
        embed_model, embed_tokenizer, config, client, strategy
    )

    if collection.count() == 0:
        logger.warning("No chunks ingested for chunk_size=%d", chunk_size)
        return {}

    all_metrics = []

    for query in queries:
        q_emb = embed_query(query, embed_model, embed_tokenizer, config["DEVICE"])
        n_results = min(5, collection.count())
        results = collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=n_results,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        docs      = results["documents"][0]
        dists     = results["distances"][0]
        embs      = results["embeddings"][0]

        # a) avg_chunk_word_count
        avg_wc = float(np.mean([len(d.split()) for d in docs])) if docs else 0.0

        # b) context_coverage
        query_words = set(query.lower().split())
        context_words = set()
        for d in docs:
            context_words.update(d.lower().split())
        coverage = min(1.0, len(context_words) / max(len(query_words) * 10, 1))

        # c) semantic_coherence - mean cosine sim between adjacent retrieved chunk embeddings
        coherence = 0.0
        if len(embs) > 1:
            sims = []
            for i in range(len(embs) - 1):
                a, b = np.array(embs[i]), np.array(embs[i + 1])
                sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
                sims.append(sim)
            coherence = float(np.mean(sims))

        # d) retrieval_score - mean cosine similarity (1 - distance)
        retrieval_score = float(np.mean([1.0 - d for d in dists])) if dists else 0.0

        # e & f) generation metrics
        answer_length_tokens = 0.0
        answer_relevance_kw  = 0.0

        if not skip_generation and gen_model is not None:
            from generate.generator import rag_answer
            from retrieve.retriever import RetrievedChunk
            chunks_obj = [
                RetrievedChunk(
                    id=results["ids"][0][i], text=docs[i],
                    score=1.0 - dists[i], metadata=results["metadatas"][0][i], rank=i + 1
                )
                for i in range(len(docs))
            ]
            result = rag_answer(
                query, chunks_obj, gen_model, gen_tokenizer,
                config["DEVICE"], templates=templates
            )
            answer = result["answer"]
            answer_length_tokens = len(answer) / 4.0
            query_toks  = set(query.lower().split())
            answer_toks = set(answer.lower().split())
            answer_relevance_kw = jaccard_similarity(query_toks, answer_toks)

        all_metrics.append({
            "avg_chunk_word_count":      avg_wc,
            "context_coverage":          coverage,
            "semantic_coherence":        coherence,
            "retrieval_score":           retrieval_score,
            "answer_length_tokens":      answer_length_tokens,
            "answer_relevance_keyword":  answer_relevance_kw,
        })

    # Average across queries
    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}

    # Composite score
    wc = avg["avg_chunk_word_count"]
    composite = (
        0.35 * avg["retrieval_score"]
        + 0.25 * avg["answer_relevance_keyword"]
        + 0.20 * avg["semantic_coherence"]
        + 0.10 * avg["context_coverage"]
        + 0.10 * (1 / (1 + abs(wc - 150) / 150))
    )
    avg["composite_score"] = round(composite, 6)
    avg["chunk_size"] = chunk_size

    # Cleanup temp collection
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    return avg


def main():
    parser = argparse.ArgumentParser(description="Select best chunk size for legal RAG")
    parser.add_argument("--strategy", default="recursive", choices=[
        "fixed", "recursive", "sentence", "semantic", "page_aware", "llm_boundary"
    ])
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--queries-file", default=None)
    args = parser.parse_args()

    config = utils.load_env()
    utils.ensure_dirs(config)

    queries = EVAL_QUERIES
    if args.queries_file:
        with open(args.queries_file) as f:
            queries = json.load(f)
        logger.info("Loaded %d queries from %s", len(queries), args.queries_file)

    corpus_files = utils.list_corpus_files(config["CORPUS_DIR"])
    sample_files = corpus_files[:3] if len(corpus_files) > 3 else corpus_files
    if not sample_files:
        logger.error("No corpus files found in %s. Add documents first.", config["CORPUS_DIR"])
        sys.exit(1)

    logger.info("Loading embedding model…")
    embed_model, embed_tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], config["DEVICE"])

    gen_model = gen_tokenizer = templates = None
    if not args.skip_generation:
        from generate.generator import load_generator, load_prompt_templates
        logger.info("Loading generator model…")
        gen_model, gen_tokenizer = load_generator(config["GENERATION_MODEL"], config["DEVICE"])
        templates = load_prompt_templates("prompt_templates.json")

    client = chromadb.PersistentClient(path=os.path.join(config["VECTOR_DB_DIR"], "_eval_tmp"))

    rows = []
    for chunk_size in tqdm(CHUNK_SIZES, desc="Evaluating chunk sizes"):
        logger.info("Evaluating chunk_size=%d", chunk_size)
        metrics = evaluate_chunk_size(
            chunk_size, sample_files, embed_model, embed_tokenizer,
            config, client, queries, args.skip_generation, args.strategy,
            gen_model, gen_tokenizer, templates
        )
        if metrics:
            rows.append(metrics)

    if not rows:
        logger.error("No results collected.")
        sys.exit(1)

    df = pd.DataFrame(rows).sort_values("composite_score", ascending=False)
    cols = ["chunk_size", "composite_score", "retrieval_score", "semantic_coherence",
            "context_coverage", "answer_relevance_keyword", "avg_chunk_word_count",
            "answer_length_tokens"]
    df = df[cols]

    # Save CSV
    out_csv = Path(config["RESULTS_DIR"]) / "chunk_size_evaluation.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Saved: %s", out_csv)

    # Save XLSX with conditional formatting
    out_xlsx = Path(config["RESULTS_DIR"]) / "chunk_size_evaluation.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
        wb = writer.book
        ws = writer.sheets["Results"]
        from openpyxl.styles import PatternFill
        green = PatternFill("solid", fgColor="C6EFCE")
        red   = PatternFill("solid", fgColor="FFC7CE")
        for col_idx, col_name in enumerate(df.columns, start=1):
            if col_name == "chunk_size":
                continue
            values = df[col_name].tolist()
            q75 = np.percentile(values, 75)
            q25 = np.percentile(values, 25)
            for row_idx, val in enumerate(values, start=2):
                cell = ws.cell(row=row_idx, column=col_idx)
                if val >= q75:
                    cell.fill = green
                elif val <= q25:
                    cell.fill = red
    logger.info("Saved: %s", out_xlsx)

    # Rich table
    table = Table(title="Chunk Size Evaluation", show_lines=True)
    for col in cols:
        table.add_column(col, justify="right")
    for _, row in df.iterrows():
        table.add_row(*[f"{row[c]:.4f}" if isinstance(row[c], float) else str(int(row[c])) for c in cols])
    console.print(table)

    winner = df.iloc[0]
    console.print(f"\n[bold green]🏆 WINNER: chunk_size={int(winner['chunk_size'])}[/bold green]")
    console.print(
        f"Composite score: {winner['composite_score']:.4f} | "
        f"Retrieval score: {winner['retrieval_score']:.4f} | "
        f"Avg word count: {winner['avg_chunk_word_count']:.0f}\n"
        f"This chunk size achieved the best balance of retrieval relevance, "
        f"semantic coherence, and context coverage for your legal corpus."
    )


if __name__ == "__main__":
    main()
"""
Experiments/compare_chunking_strategies.py - Compare all 6 chunking strategies × 5 chunk sizes.

Produces a 6×5 matrix of composite scores and saves a heatmap XLSX report.

Run: python -m Experiments.compare_chunking_strategies [--skip-generation]
"""

import argparse
import hashlib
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
from ingest.chunking import CHUNKING_STRATEGIES, get_chunker
from ingest.generate_embeddings import embed_query, embed_texts, load_embedding_model
from Experiments.select_best_chunk_size import (
    EVAL_QUERIES, compute_doc_id, jaccard_similarity
)

logger = utils.get_logger(__name__)
console = Console()

TEST_CHUNK_SIZES = [80, 150, 256, 350, 500]


def build_temp_collection(
    corpus_files, strategy, chunk_size, overlap, collection_name,
    embed_model, embed_tokenizer, config, client
):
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
        embeddings = embed_texts(chunks, embed_model, embed_tokenizer, config["DEVICE"])
        collection.upsert(ids=ids, embeddings=embeddings.tolist(), documents=chunks, metadatas=metas)

    return collection


def chunk_boundary_quality(chunks: List[str]) -> float:
    """Proportion of chunks ending on a sentence boundary."""
    if not chunks:
        return 0.0
    good = sum(1 for c in chunks if c.rstrip()[-1:] in {'.', '?', '!', '"'})
    return good / len(chunks)


def evaluate_cell(
    strategy, chunk_size, corpus_files, embed_model, embed_tokenizer,
    config, client, queries, skip_generation, gen_model=None, gen_tokenizer=None, templates=None
) -> dict:
    overlap = max(1, chunk_size // 8)
    collection_name = f"eval_{strategy}_{chunk_size}"

    t0 = time.time()
    collection = build_temp_collection(
        corpus_files, strategy, chunk_size, overlap, collection_name,
        embed_model, embed_tokenizer, config, client
    )
    processing_time = time.time() - t0

    if collection.count() == 0:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        return {}

    # Chunk boundary quality - re-chunk first file for measurement
    bq = 0.0
    if corpus_files:
        try:
            text = utils.read_file(corpus_files[0])
            chunks = get_chunker(strategy)(text, chunk_size, overlap)
            bq = chunk_boundary_quality(chunks)
        except Exception:
            pass

    per_query_metrics = []
    for query in queries:
        q_emb = embed_query(query, embed_model, embed_tokenizer, config["DEVICE"])
        n = min(5, collection.count())
        results = collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=n,
            include=["documents", "distances", "embeddings"],
        )
        docs  = results["documents"][0]
        dists = results["distances"][0]
        embs  = results["embeddings"][0]

        retrieval_score = float(np.mean([1.0 - d for d in dists])) if dists else 0.0

        coherence = 0.0
        if len(embs) > 1:
            sims = []
            for i in range(len(embs) - 1):
                a, b = np.array(embs[i]), np.array(embs[i + 1])
                sims.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
            coherence = float(np.mean(sims))

        arv = 0.0
        if not skip_generation and gen_model is not None:
            from generate.generator import rag_answer
            from retrieve.retriever import RetrievedChunk
            chunks_obj = [
                RetrievedChunk(id=results["ids"][0][i], text=docs[i],
                               score=1.0 - dists[i], metadata={}, rank=i + 1)
                for i in range(len(docs))
            ]
            res = rag_answer(query, chunks_obj, gen_model, gen_tokenizer,
                             config["DEVICE"], templates=templates)
            q_toks = set(query.lower().split())
            a_toks = set(res["answer"].lower().split())
            arv = jaccard_similarity(q_toks, a_toks)

        per_query_metrics.append({
            "retrieval_score": retrieval_score,
            "semantic_coherence": coherence,
            "answer_relevance_keyword": arv,
        })

    avg = {k: float(np.mean([m[k] for m in per_query_metrics])) for k in per_query_metrics[0]}
    avg["chunk_boundary_quality"] = bq
    avg["processing_time_sec"] = round(processing_time, 3)

    wc = chunk_size  # proxy
    composite = (
        0.35 * avg["retrieval_score"]
        + 0.25 * avg["answer_relevance_keyword"]
        + 0.20 * avg["semantic_coherence"]
        + 0.10 * avg["chunk_boundary_quality"]
        + 0.10 * (1 / (1 + abs(wc - 150) / 150))
    )
    avg["composite_score"] = round(composite, 6)
    avg["strategy"]   = strategy
    avg["chunk_size"] = chunk_size

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    return avg


def main():
    parser = argparse.ArgumentParser(description="Compare chunking strategies × chunk sizes")
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    config = utils.load_env()
    utils.ensure_dirs(config)

    corpus_files = utils.list_corpus_files(config["CORPUS_DIR"])
    sample_files = corpus_files[:3] if len(corpus_files) > 3 else corpus_files
    if not sample_files:
        logger.error("No corpus files found. Add documents to %s first.", config["CORPUS_DIR"])
        sys.exit(1)

    logger.info("Loading embedding model…")
    embed_model, embed_tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], config["DEVICE"])

    gen_model = gen_tokenizer = templates = None
    if not args.skip_generation:
        from generate.generator import load_generator, load_prompt_templates
        logger.info("Loading generator model…")
        gen_model, gen_tokenizer = load_generator(config["GENERATION_MODEL"], config["DEVICE"])
        templates = load_prompt_templates("prompt_templates.json")

    client = chromadb.PersistentClient(path=os.path.join(config["VECTOR_DB_DIR"], "_eval_strat_tmp"))

    rows = []
    total = len(CHUNKING_STRATEGIES) * len(TEST_CHUNK_SIZES)
    with tqdm(total=total, desc="Strategy × chunk_size") as pbar:
        for strategy in CHUNKING_STRATEGIES:
            for chunk_size in TEST_CHUNK_SIZES:
                pbar.set_description(f"{strategy} | size={chunk_size}")
                row = evaluate_cell(
                    strategy, chunk_size, sample_files, embed_model, embed_tokenizer,
                    config, client, EVAL_QUERIES, args.skip_generation,
                    gen_model, gen_tokenizer, templates,
                )
                if row:
                    rows.append(row)
                pbar.update(1)

    if not rows:
        logger.error("No results collected.")
        sys.exit(1)

    df = pd.DataFrame(rows)
    col_order = ["strategy", "chunk_size", "retrieval_score", "semantic_coherence",
                 "answer_relevance_keyword", "chunk_boundary_quality",
                 "processing_time_sec", "composite_score"]
    df = df[col_order].sort_values("composite_score", ascending=False)

    # CSV
    out_csv = Path(config["RESULTS_DIR"]) / "chunking_strategy_comparison.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Saved: %s", out_csv)

    # XLSX with 3 sheets
    out_xlsx = Path(config["RESULTS_DIR"]) / "chunking_strategy_matrix.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        # Sheet 1: pivot heatmap
        pivot = df.pivot(index="strategy", columns="chunk_size", values="composite_score")
        pivot.to_excel(writer, sheet_name="Composite Scores")
        ws1 = writer.sheets["Composite Scores"]
        from openpyxl.styles import PatternFill
        green = PatternFill("solid", fgColor="C6EFCE")
        red   = PatternFill("solid", fgColor="FFC7CE")
        all_vals = pivot.values.flatten()
        all_vals = all_vals[~np.isnan(all_vals.astype(float))]
        q75 = np.percentile(all_vals, 75)
        q25 = np.percentile(all_vals, 25)
        for row in ws1.iter_rows(min_row=2, min_col=2):
            for cell in row:
                if cell.value is not None:
                    try:
                        v = float(cell.value)
                        cell.fill = green if v >= q75 else (red if v <= q25 else PatternFill())
                    except (TypeError, ValueError):
                        pass

        # Sheet 2: all metrics
        df.to_excel(writer, sheet_name="All Metrics", index=False)

        # Sheet 3: best per strategy
        best_per = df.groupby("strategy").apply(lambda g: g.loc[g["composite_score"].idxmax()])
        best_per = best_per.reset_index(drop=True)[["strategy", "chunk_size", "composite_score"]]
        best_per.to_excel(writer, sheet_name="Best Per Strategy", index=False)

    logger.info("Saved: %s", out_xlsx)

    # Top 5 Rich table
    table = Table(title="Top 5 Strategy × Chunk Size Combos", show_lines=True)
    for col in col_order:
        table.add_column(col, justify="right")
    for _, row in df.head(5).iterrows():
        table.add_row(*[
            f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c])
            for c in col_order
        ])
    console.print(table)

    best = df.iloc[0]
    console.print(
        f"\n[bold green]🏆 BEST: strategy='{best['strategy']}', "
        f"chunk_size={int(best['chunk_size'])}, "
        f"composite={best['composite_score']:.4f}[/bold green]"
    )
    console.print(
        f"Recommendation: Use [bold]{best['strategy']}[/bold] with "
        f"chunk_size=[bold]{int(best['chunk_size'])}[/bold] for your legal corpus."
    )


if __name__ == "__main__":
    main()
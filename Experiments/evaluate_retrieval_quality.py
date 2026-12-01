"""
Experiments/evaluate_retrieval_quality.py - Rigorous retrieval quality evaluation.

Computes P@K, Recall@K, MRR, NDCG@K, HitRate@K, semantic similarity, diversity,
and source coverage. Compares 3 retrieval modes: pure vector, BM25 re-rank, hybrid.

Requires: populated ChromaDB collection (run ingest first).
Run: python -m Experiments.evaluate_retrieval_quality [--top-k 10] [--golden-dataset path.json]
"""

import argparse
import json
import logging
import math
import os
import re
import sys
from pathlib import Path
from typing import List, Dict

import chromadb
import numpy as np
import pandas as pd
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils
from ingest.generate_embeddings import embed_query, embed_texts, load_embedding_model
from retrieve.retriever import (
    RetrievedChunk, hybrid_retrieve, load_collection, rerank_bm25, retrieve
)

logger = utils.get_logger(__name__)
console = Console()

DEFAULT_GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"


def load_or_generate_golden_dataset(path: str, collection, embed_model, embed_tokenizer, config: dict) -> List[dict]:
    """Load golden dataset JSON or auto-generate one from random corpus chunks."""
    if Path(path).exists():
        with open(path) as f:
            data = json.load(f)
        logger.info("Loaded %d golden entries from %s", len(data), path)
        return data

    logger.warning("golden_dataset.json not found - auto-generating synthetic golden data.")
    logger.warning("Auto-generated golden data reduces metric validity.")

    from sklearn.feature_extraction.text import TfidfVectorizer

    results = collection.get(limit=min(50, collection.count()), include=["documents", "metadatas"])
    docs  = results["documents"]
    if not docs:
        logger.error("Collection is empty. Run ingest first.")
        sys.exit(1)

    # Sample 10 diverse docs
    indices = np.random.choice(len(docs), size=min(10, len(docs)), replace=False)
    sample_docs = [docs[i] for i in indices]

    vectorizer = TfidfVectorizer(max_features=20, stop_words="english")
    try:
        tfidf = vectorizer.fit_transform(sample_docs)
        feature_names = vectorizer.get_feature_names_out()
    except Exception:
        feature_names = []

    golden = []
    for i, doc in enumerate(sample_docs):
        if len(feature_names) > 0:
            row = tfidf[i].toarray()[0]
            top_idx = row.argsort()[-3:][::-1]
            keywords = [feature_names[j] for j in top_idx if row[j] > 0]
        else:
            keywords = doc.split()[:3]
        query = " ".join(keywords)
        golden.append({
            "query": query,
            "relevant_keywords": keywords,
            "relevant_chunk_ids": [],
        })

    # Save auto-generated
    auto_path = Path(config["RESULTS_DIR"]) / "golden_dataset_auto.json"
    with open(auto_path, "w") as f:
        json.dump(golden, f, indent=2)
    logger.info("Auto-generated golden dataset saved: %s", auto_path)
    return golden


def is_relevant(chunk_text: str, chunk_id: str, relevant_keywords: List[str], relevant_chunk_ids: List[str]) -> bool:
    if chunk_id in relevant_chunk_ids:
        return True
    text_lower = chunk_text.lower()
    matches = sum(1 for kw in relevant_keywords if kw.lower() in text_lower)
    return matches >= 2


def precision_at_k(retrieved: List[RetrievedChunk], k: int, keywords: List[str], chunk_ids: List[str]) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    rel = sum(1 for c in top if is_relevant(c.text, c.id, keywords, chunk_ids))
    return rel / k


def recall_at_k(retrieved: List[RetrievedChunk], k: int, keywords: List[str], chunk_ids: List[str], total_relevant: int) -> float:
    if total_relevant == 0:
        return 0.0
    top = retrieved[:k]
    rel = sum(1 for c in top if is_relevant(c.text, c.id, keywords, chunk_ids))
    return rel / total_relevant


def mean_reciprocal_rank(retrieved: List[RetrievedChunk], keywords: List[str], chunk_ids: List[str]) -> float:
    for i, c in enumerate(retrieved, start=1):
        if is_relevant(c.text, c.id, keywords, chunk_ids):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: List[RetrievedChunk], k: int, keywords: List[str], chunk_ids: List[str]) -> float:
    def dcg(rels):
        return sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    rels = [1 if is_relevant(c.text, c.id, keywords, chunk_ids) else 0 for c in retrieved[:k]]
    ideal = sorted(rels, reverse=True)
    dcg_val  = dcg(rels)
    idcg_val = dcg(ideal)
    return dcg_val / idcg_val if idcg_val > 0 else 0.0


def hit_rate_at_k(retrieved: List[RetrievedChunk], k: int, keywords: List[str], chunk_ids: List[str]) -> float:
    return 1.0 if any(is_relevant(c.text, c.id, keywords, chunk_ids) for c in retrieved[:k]) else 0.0


def diversity_score(chunks: List[RetrievedChunk]) -> float:
    """Mean pairwise cosine distance between retrieved chunk embeddings."""
    if len(chunks) < 2:
        return 0.0
    # Re-use stored scores as proxy; true diversity needs raw embeddings
    scores = [c.score for c in chunks]
    diffs = []
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            diffs.append(abs(scores[i] - scores[j]))
    return float(np.mean(diffs)) if diffs else 0.0


def source_coverage(chunks: List[RetrievedChunk], total_sources: int) -> float:
    distinct = len({c.metadata.get("source", "") for c in chunks})
    return distinct / max(total_sources, 1)


def evaluate_mode(
    mode: str,
    golden: List[dict],
    collection,
    embed_model,
    embed_tokenizer,
    config: dict,
    top_k: int,
    total_sources: int,
) -> List[dict]:
    rows = []
    for entry in tqdm(golden, desc=f"Mode {mode}"):
        query    = entry["query"]
        keywords = entry.get("relevant_keywords", [])
        chunk_ids = entry.get("relevant_chunk_ids", [])

        if mode == "A":
            chunks = retrieve(query, collection, embed_model, embed_tokenizer, config["DEVICE"], top_k=top_k)
        elif mode == "B":
            chunks = retrieve(query, collection, embed_model, embed_tokenizer, config["DEVICE"], top_k=top_k)
            chunks = rerank_bm25(query, chunks, top_k=top_k)
        else:  # C
            chunks = hybrid_retrieve(query, collection, embed_model, embed_tokenizer, config["DEVICE"], top_k=top_k)

        # Estimate total relevant in collection (keyword scan of up to 200 docs)
        sample = collection.get(limit=min(200, collection.count()), include=["documents", "metadatas"])
        total_rel = sum(
            1 for doc, did in zip(sample["documents"], sample["ids"])
            if is_relevant(doc, did, keywords, chunk_ids)
        )
        total_rel = max(total_rel, 1)

        q_emb = embed_query(query, embed_model, embed_tokenizer, config["DEVICE"])
        avg_sem_sim = float(np.mean([c.score for c in chunks])) if chunks else 0.0

        rows.append({
            "query":           query,
            "mode":            mode,
            "P@1":             precision_at_k(chunks, 1,  keywords, chunk_ids),
            "P@3":             precision_at_k(chunks, 3,  keywords, chunk_ids),
            "P@5":             precision_at_k(chunks, 5,  keywords, chunk_ids),
            "P@10":            precision_at_k(chunks, 10, keywords, chunk_ids),
            "R@5":             recall_at_k(chunks, 5,  keywords, chunk_ids, total_rel),
            "R@10":            recall_at_k(chunks, 10, keywords, chunk_ids, total_rel),
            "MRR":             mean_reciprocal_rank(chunks, keywords, chunk_ids),
            "NDCG@5":          ndcg_at_k(chunks, 5,  keywords, chunk_ids),
            "NDCG@10":         ndcg_at_k(chunks, 10, keywords, chunk_ids),
            "HitRate@1":       hit_rate_at_k(chunks, 1, keywords, chunk_ids),
            "HitRate@3":       hit_rate_at_k(chunks, 3, keywords, chunk_ids),
            "HitRate@5":       hit_rate_at_k(chunks, 5, keywords, chunk_ids),
            "avg_semantic_sim": avg_sem_sim,
            "diversity_score":  diversity_score(chunks),
            "source_coverage":  source_coverage(chunks, total_sources),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--top-k",          type=int, default=10)
    parser.add_argument("--golden-dataset", default=str(DEFAULT_GOLDEN_PATH))
    args = parser.parse_args()

    config = utils.load_env()
    utils.ensure_dirs(config)

    logger.info("Loading embedding model…")
    embed_model, embed_tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], config["DEVICE"])

    try:
        collection = load_collection(config)
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)

    golden = load_or_generate_golden_dataset(
        args.golden_dataset, collection, embed_model, embed_tokenizer, config
    )

    total_sources = len({
        m.get("source", "")
        for m in collection.get(limit=collection.count(), include=["metadatas"])["metadatas"]
    })

    all_rows = []
    for mode in ["A", "B", "C"]:
        all_rows.extend(evaluate_mode(
            mode, golden, collection, embed_model, embed_tokenizer,
            config, args.top_k, total_sources
        ))

    df = pd.DataFrame(all_rows)

    # CSV
    out_csv = Path(config["RESULTS_DIR"]) / "retrieval_quality_report.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Saved: %s", out_csv)

    metric_cols = [c for c in df.columns if c not in ("query", "mode")]

    with pd.ExcelWriter(
        Path(config["RESULTS_DIR"]) / "retrieval_quality_report.xlsx", engine="openpyxl"
    ) as writer:
        # Sheet 1: summary per mode
        summary = df.groupby("mode")[metric_cols].mean().reset_index()
        summary.to_excel(writer, sheet_name="Summary", index=False)
        ws = writer.sheets["Summary"]
        from openpyxl.styles import PatternFill
        green = PatternFill("solid", fgColor="C6EFCE")
        for col_idx, col in enumerate(metric_cols, start=2):
            vals = summary[col].tolist()
            best_row = vals.index(max(vals)) + 2
            ws.cell(row=best_row, column=col_idx).fill = green

        # Sheet 2: per-query
        df.to_excel(writer, sheet_name="Per-Query", index=False)

        # Sheet 3: bar chart PNG + embed
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        key_metrics = ["P@5", "MRR", "NDCG@5", "HitRate@5", "avg_semantic_sim"]
        x = np.arange(len(key_metrics))
        width = 0.25
        for i, mode in enumerate(["A", "B", "C"]):
            vals = [summary.loc[summary["mode"] == mode, m].values[0] for m in key_metrics]
            ax.bar(x + i * width, vals, width, label=f"Mode {mode}")
        ax.set_xticks(x + width)
        ax.set_xticklabels(key_metrics)
        ax.set_ylabel("Score")
        ax.set_title("Retrieval Mode Comparison")
        ax.legend()
        chart_path = Path(config["RESULTS_DIR"]) / "retrieval_mode_comparison.png"
        fig.savefig(chart_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        logger.info("Saved chart: %s", chart_path)

        from openpyxl.drawing.image import Image as XLImage
        ws3 = writer.book.create_sheet("Mode Comparison Chart")
        img = XLImage(str(chart_path))
        ws3.add_image(img, "A1")

    # Console summary
    table = Table(title="Retrieval Mode Comparison (Means)", show_lines=True)
    table.add_column("Metric")
    for mode in ["A (Vector)", "B (BM25)", "C (Hybrid)"]:
        table.add_column(mode, justify="right")

    mode_map = {"A (Vector)": "A", "B (BM25)": "B", "C (Hybrid)": "C"}
    for metric in key_metrics:
        row_vals = [metric]
        for label, code in mode_map.items():
            v = summary.loc[summary["mode"] == code, metric].values
            row_vals.append(f"{v[0]:.4f}" if len(v) > 0 else "N/A")
        table.add_row(*row_vals)
    console.print(table)

    best_modes = {}
    for metric in key_metrics:
        vals = {code: summary.loc[summary["mode"] == code, metric].values[0]
                for code in ["A", "B", "C"]}
        best_modes[metric] = max(vals, key=vals.get)
    winner = max(set(best_modes.values()), key=list(best_modes.values()).count)
    mode_names = {"A": "Pure Vector", "B": "Vector + BM25 Re-rank", "C": "Hybrid (alpha=0.6)"}
    console.print(
        f"\n[bold green]Recommendation: Mode {winner} ({mode_names[winner]}) "
        f"wins the most metrics.[/bold green]"
    )


if __name__ == "__main__":
    main()
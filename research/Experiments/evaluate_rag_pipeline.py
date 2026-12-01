"""
Experiments/evaluate_rag_pipeline.py - End-to-end RAG evaluation.

Computes custom metrics (faithfulness, ROUGE-L, BLEU, hallucination rate, latency)
and optionally RAGAS metrics. Runs ablation study across 3 configs.

Run: python -m Experiments.evaluate_rag_pipeline [--skip-ragas] [--skip-generation] [--configs 1,2,3]
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils
from ingest.generate_embeddings import load_embedding_model
from retrieve.retriever import hybrid_retrieve, load_collection, rerank_bm25, retrieve
from generate.generator import load_generator, load_prompt_templates, rag_answer
from Experiments.evaluate_retrieval_quality import (
    load_or_generate_golden_dataset, is_relevant
)

logger = utils.get_logger(__name__)
console = Console()

ABLATION_CONFIGS = [
    {"top_k": 3, "template": "default_qa",             "hybrid": False, "label": "Config1"},
    {"top_k": 5, "template": "chain_of_thought_legal",  "hybrid": False, "label": "Config2"},
    {"top_k": 7, "template": "default_qa",              "hybrid": True,  "label": "Config3"},
]


# ─── BLEU (from scratch with nltk) ───────────────────────────────────────────

def _ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def bleu_n(hypothesis: str, reference: str, n: int) -> float:
    hyp_toks = hypothesis.lower().split()
    ref_toks = reference.lower().split()
    hyp_ng = _ngrams(hyp_toks, n)
    ref_ng = _ngrams(ref_toks, n)
    if not hyp_ng:
        return 0.0
    ref_counts = {}
    for ng in ref_ng:
        ref_counts[ng] = ref_counts.get(ng, 0) + 1
    matches = 0
    for ng in hyp_ng:
        if ref_counts.get(ng, 0) > 0:
            matches += 1
            ref_counts[ng] -= 1
    return matches / len(hyp_ng)

def rouge_l(hypothesis: str, reference: str) -> float:
    """Compute ROUGE-L F1 score."""
    hyp = hypothesis.lower().split()
    ref = reference.lower().split()
    m, n = len(ref), len(hyp)
    if m == 0 or n == 0:
        return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if ref[i-1] == hyp[j-1] else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    prec = lcs / n if n > 0 else 0.0
    rec  = lcs / m if m > 0 else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# ─── Hallucination detection ──────────────────────────────────────────────────

_ENTITY_PATTERNS = [
    re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b"),             # Person names
    re.compile(r"\b[A-Z]{2,}\b"),                             # Acronyms / ORG
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),        # Dates
    re.compile(r"\bSection \d+[\.\d]*\b", re.IGNORECASE),     # Legal sections
    re.compile(r"\bArticle \d+[\.\d]*\b", re.IGNORECASE),
]

def hallucination_rate(answer: str, context: str) -> float:
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    flagged = 0
    for sent in sentences:
        entities = []
        for pat in _ENTITY_PATTERNS:
            entities.extend(pat.findall(sent))
        if not entities:
            continue
        if any(ent not in context for ent in entities):
            flagged += 1
    return flagged / max(len(sentences), 1)


# ─── Faithfulness ────────────────────────────────────────────────────────────

def faithfulness_score(answer: str, context: str) -> float:
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    if not sentences:
        return 1.0
    supported = 0
    context_toks = set(context.lower().split())
    for sent in sentences:
        sent_toks = set(sent.lower().split())
        if not sent_toks:
            continue
        overlap = len(sent_toks & context_toks) / len(sent_toks)
        if overlap >= 0.6:
            supported += 1
    return supported / len(sentences)


# ─── Main evaluation ─────────────────────────────────────────────────────────

def run_config(
    cfg: dict,
    golden: List[dict],
    collection,
    embed_model,
    embed_tokenizer,
    gen_model,
    gen_tokenizer,
    config: dict,
    templates: dict,
    skip_generation: bool,
) -> List[dict]:
    rows = []
    for entry in tqdm(golden, desc=cfg["label"]):
        query    = entry["query"]
        ref_ans  = entry.get("answer", "")
        keywords = entry.get("relevant_keywords", [])
        chunk_ids = entry.get("relevant_chunk_ids", [])

        # Retrieval
        t0 = time.time()
        if cfg["hybrid"]:
            chunks = hybrid_retrieve(query, collection, embed_model, embed_tokenizer,
                                     config["DEVICE"], top_k=cfg["top_k"])
        else:
            chunks = retrieve(query, collection, embed_model, embed_tokenizer,
                              config["DEVICE"], top_k=cfg["top_k"])
        retrieve_ms = (time.time() - t0) * 1000

        # Generation
        answer = ""
        gen_ms = 0.0
        if not skip_generation:
            t1 = time.time()
            result = rag_answer(
                question=query,
                chunks=chunks,
                model=config["GENERATION_MODEL"],
                template_name=cfg["template"],
                templates=templates,
            )
            gen_ms = (time.time() - t1) * 1000
            answer = result["answer"]
            context = result["context"]
        else:
            context = " ".join(c.text for c in chunks)

        total_ms = retrieve_ms + gen_ms

        # Context metrics
        ctx_prec = sum(1 for c in chunks if is_relevant(c.text, c.id, keywords, chunk_ids)) / max(len(chunks), 1)
        ctx_recall = sum(
            1 for kw in keywords if kw.lower() in context.lower()
        ) / max(len(keywords), 1)

        row = {
            "config":            cfg["label"],
            "query":             query,
            "faithfulness":      faithfulness_score(answer, context) if answer else 0.0,
            "rouge_l":           rouge_l(answer, ref_ans) if ref_ans and answer else 0.0,
            "bleu_1":            bleu_n(answer, ref_ans, 1) if ref_ans and answer else 0.0,
            "bleu_2":            bleu_n(answer, ref_ans, 2) if ref_ans and answer else 0.0,
            "context_precision": ctx_prec,
            "context_recall":    ctx_recall,
            "hallucination_rate": hallucination_rate(answer, context) if answer else 0.0,
            "retrieve_ms":       round(retrieve_ms, 1),
            "generate_ms":       round(gen_ms, 1),
            "total_ms":          round(total_ms, 1),
        }
        rows.append(row)
    return rows


def run_ragas_section(golden: List[dict], collection, embed_model, embed_tokenizer,
                      gen_model, gen_tokenizer, config: dict, templates: dict) -> Optional[pd.DataFrame]:
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness, answer_relevancy, context_precision, context_recall
        )
        from datasets import Dataset
    except Exception as exc:
        logger.warning("RAGAS import failed: %s - skipping Section B.", exc)
        return None

    records = []
    for entry in tqdm(golden, desc="RAGAS"):
        query = entry["query"]
        chunks = retrieve(query, collection, embed_model, embed_tokenizer,
                          config["DEVICE"], top_k=5)
        if not chunks:
            continue
        result = rag_answer(
            question=query,
            chunks=chunks,
            model=config["GENERATION_MODEL"],
            templates=templates,
        )
        records.append({
            "question": query,
            "answer":   result["answer"],
            "contexts": [c.text for c in chunks],
            "ground_truth": entry.get("answer", result["answer"]),
        })

    if not records:
        return None

    try:
        ds = Dataset.from_list(records)
        ragas_result = evaluate(ds, metrics=[faithfulness, answer_relevancy,
                                             context_precision, context_recall])
        return ragas_result.to_pandas()
    except Exception as exc:
        logger.warning("RAGAS evaluation failed: %s", exc)
        return None


def main():
    parser = argparse.ArgumentParser(description="End-to-end RAG pipeline evaluation")
    parser.add_argument("--skip-ragas",       action="store_true")
    parser.add_argument("--skip-generation",  action="store_true")
    parser.add_argument("--configs",          default="1,2,3")
    parser.add_argument("--golden-dataset",   default=str(Path(__file__).parent / "golden_dataset.json"))
    args = parser.parse_args()

    config_indices = [int(x) - 1 for x in args.configs.split(",")]
    selected_configs = [ABLATION_CONFIGS[i] for i in config_indices if i < len(ABLATION_CONFIGS)]

    config = utils.load_env()
    utils.ensure_dirs(config)

    logger.info("Loading embedding model…")
    embed_model, embed_tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], config["DEVICE"])

    gen_model = gen_tokenizer = None
    if not args.skip_generation:
        logger.info("Loading generator model…")
        gen_model, gen_tokenizer = load_generator(config["GENERATION_MODEL"], config["DEVICE"])

    try:
        collection = load_collection(config)
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)

    templates = load_prompt_templates("prompt_templates.json")
    golden = load_or_generate_golden_dataset(
        args.golden_dataset, collection, embed_model, embed_tokenizer, config
    )

    # Section A
    all_rows = []
    for cfg in selected_configs:
        rows = run_config(cfg, golden, collection, embed_model, embed_tokenizer,
                          gen_model, gen_tokenizer, config, templates, args.skip_generation)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    out_csv = Path(config["RESULTS_DIR"]) / "rag_evaluation_report.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Saved: %s", out_csv)

    # Section B - RAGAS
    ragas_df = None
    if not args.skip_ragas and not args.skip_generation and gen_model is not None:
        ragas_df = run_ragas_section(golden, collection, embed_model, embed_tokenizer,
                                     gen_model, gen_tokenizer, config, templates)

    metric_cols = ["faithfulness", "rouge_l", "bleu_1", "bleu_2",
                   "context_precision", "context_recall", "hallucination_rate",
                   "retrieve_ms", "generate_ms", "total_ms"]

    summary = df.groupby("config")[metric_cols].mean().reset_index()
    best_config_row = summary.loc[summary["faithfulness"].idxmax()]
    best_config = best_config_row["config"]

    # XLSX
    out_xlsx = Path(config["RESULTS_DIR"]) / "rag_evaluation_report.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        from openpyxl.styles import PatternFill
        green = PatternFill("solid", fgColor="C6EFCE")

        # Sheet 1: Executive Summary
        summary.to_excel(writer, sheet_name="Executive Summary", index=False)
        ws = writer.sheets["Executive Summary"]
        for col_idx, col in enumerate(metric_cols, start=2):
            vals = summary[col].tolist()
            best_row = (vals.index(min(vals)) if col == "hallucination_rate" else vals.index(max(vals))) + 2
            ws.cell(row=best_row, column=col_idx).fill = green

        # Sheet 2: Custom Metrics
        df.to_excel(writer, sheet_name="Custom Metrics Detail", index=False)

        # Sheet 3: RAGAS
        if ragas_df is not None:
            ragas_df.to_excel(writer, sheet_name="RAGAS Metrics Detail", index=False)

        # Sheet 4: Ablation
        ablation_summary = summary[["config"] + metric_cols]
        ablation_summary.to_excel(writer, sheet_name="Ablation Study", index=False)

        # Sheet 5: Latency chart
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        lat_cols = ["retrieve_ms", "generate_ms"]
        x = np.arange(len(summary))
        width = 0.35
        for i, col in enumerate(lat_cols):
            ax.bar(x + i * width, summary[col], width, label=col)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(summary["config"])
        ax.set_ylabel("Milliseconds")
        ax.set_title("Latency Breakdown by Config")
        ax.legend()
        chart_path = Path(config["RESULTS_DIR"]) / "rag_latency_breakdown.png"
        fig.savefig(chart_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        from openpyxl.drawing.image import Image as XLImage
        ws5 = writer.book.create_sheet("Latency Breakdown")
        ws5.add_image(XLImage(str(chart_path)), "A1")

    logger.info("Saved: %s", out_xlsx)

    # JSON summary
    summary_json = {
        "timestamp": datetime.utcnow().isoformat(),
        "best_config": best_config,
        "mean_metrics": {
            row["config"]: {k: round(row[k], 4) for k in metric_cols}
            for _, row in summary.iterrows()
        },
    }
    json_path = Path(config["RESULTS_DIR"]) / "rag_evaluation_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary_json, f, indent=2)
    logger.info("Saved: %s", json_path)

    # Console scorecard
    table = Table(title="RAG Evaluation Scorecard", show_lines=True)
    table.add_column("Metric")
    for cfg in selected_configs:
        table.add_column(cfg["label"], justify="right")
    for metric in metric_cols:
        row_vals = [metric]
        for cfg in selected_configs:
            v = summary.loc[summary["config"] == cfg["label"], metric].values
            row_vals.append(f"{v[0]:.4f}" if len(v) > 0 else "N/A")
        table.add_row(*row_vals)
    console.print(table)
    console.print(f"\n[bold green]🏆 Best config: {best_config}[/bold green]")


if __name__ == "__main__":
    main()
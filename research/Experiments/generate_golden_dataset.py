"""
Experiments/generate_golden_dataset.py - Build a golden evaluation dataset.

Modes:
  --auto   : fully automatic (TF-IDF keywords + LLM query generation)
  --guided : semi-automatic with user confirmation of each entry

Outputs: results/golden_dataset_auto.json or results/golden_dataset_guided.json

Run: python -m Experiments.generate_golden_dataset [--auto | --guided]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils
from ingest.generate_embeddings import load_embedding_model
from retrieve.retriever import load_collection, retrieve
from generate.generator import load_generator, load_prompt_templates, rag_answer

logger = utils.get_logger(__name__)


def extract_tfidf_keywords(text: str, top_n: int = 5) -> list:
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        vectorizer = TfidfVectorizer(max_features=100, stop_words="english")
        tfidf = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf.toarray()[0]
        top_idx = scores.argsort()[-top_n:][::-1]
        return [feature_names[i] for i in top_idx if scores[i] > 0]
    except Exception:
        return text.split()[:top_n]


def sample_diverse_chunks(collection, n: int = 20) -> list:
    """Sample diverse chunks by spreading across source files."""
    all_data = collection.get(
        limit=min(500, collection.count()),
        include=["documents", "metadatas"]
    )
    docs  = all_data["documents"]
    metas = all_data["metadatas"]
    ids   = all_data["ids"]

    if not docs:
        return []

    # Group by source
    from collections import defaultdict
    by_source = defaultdict(list)
    for doc, meta, did in zip(docs, metas, ids):
        by_source[meta.get("source", "unknown")].append((doc, meta, did))

    selected = []
    sources = list(by_source.keys())
    per_source = max(1, n // len(sources))
    for source in sources:
        entries = by_source[source]
        indices = np.random.choice(len(entries), size=min(per_source, len(entries)), replace=False)
        for i in indices:
            selected.append(entries[i])
        if len(selected) >= n:
            break

    return selected[:n]


def generate_candidate_query(chunk_text: str, gen_model, gen_tokenizer, device: str) -> str:
    """Ask the LLM to produce a question answered by the chunk."""
    from generate.generator import generate_answer
    prompt = (
        "<|system|>\nYou are a legal question generator.\n<|end|>\n"
        "<|user|>\nGiven this legal text excerpt, write one specific legal question "
        "that this text answers. Output only the question, nothing else.\n\n"
        f"Text:\n{chunk_text[:800]}\n<|end|>\n<|assistant|>\n"
    )
    try:
        return generate_answer(prompt, gen_model, gen_tokenizer, device, max_new_tokens=64)
    except Exception as exc:
        logger.warning("Query generation failed: %s", exc)
        return " ".join(chunk_text.split()[:8]) + "?"


def build_entry(
    doc: str, meta: dict, doc_id: str,
    gen_model, gen_tokenizer, config: dict,
    collection, embed_model, embed_tokenizer, templates: dict
) -> dict:
    keywords = extract_tfidf_keywords(doc, top_n=5)
    query = generate_candidate_query(doc, gen_model, gen_tokenizer, config["DEVICE"])

    # Generate reference answer
    chunks = retrieve(query, collection, embed_model, embed_tokenizer, config["DEVICE"], top_k=5)
    result = rag_answer(query, chunks, gen_model, gen_tokenizer,
                        config["GENERATION_MODEL"], templates=templates)

    return {
        "query":               query,
        "relevant_keywords":   keywords,
        "relevant_chunk_ids":  [doc_id],
        "answer":              result["answer"],
    }


def main():
    parser = argparse.ArgumentParser(description="Generate golden evaluation dataset")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--auto",   action="store_true", help="Fully automatic mode")
    group.add_argument("--guided", action="store_true", help="Semi-automatic with user confirmation")
    args = parser.parse_args()

    config = utils.load_env()
    utils.ensure_dirs(config)

    logger.info("Loading models…")
    embed_model, embed_tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], config["DEVICE"])
    gen_model, gen_tokenizer = load_generator(config["GENERATION_MODEL"], config["DEVICE"])
    templates = load_prompt_templates("prompt_templates.json")

    try:
        collection = load_collection(config)
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)

    chunks = sample_diverse_chunks(collection, n=20)
    if not chunks:
        logger.error("No chunks found in collection. Run ingest first.")
        sys.exit(1)

    golden_entries = []

    for doc, meta, doc_id in tqdm(chunks, desc="Generating golden entries"):
        keywords = extract_tfidf_keywords(doc, top_n=5)
        query    = generate_candidate_query(doc, gen_model, gen_tokenizer, config["DEVICE"])

        retrieval_chunks = retrieve(
            query, collection, embed_model, embed_tokenizer, config["DEVICE"], top_k=5
        )
        result = rag_answer(question=query, chunks=retrieval_chunks, model=config["GENERATION_MODEL"], template_name="default_qa", templates=templates)
        ref_answer = result["answer"]

        entry = {
            "query":              query,
            "relevant_keywords":  keywords,
            "relevant_chunk_ids": [doc_id],
            "answer":             ref_answer,
        }

        if args.guided:
            print("\n" + "=" * 70)
            print(f"CHUNK (first 300 chars):\n{doc[:300]}\n")
            print(f"SUGGESTED QUERY:    {query}")
            print(f"SUGGESTED KEYWORDS: {keywords}")
            print(f"GENERATED ANSWER:   {ref_answer[:200]}")
            print("=" * 70)
            choice = input("[A]ccept / [E]dit query / [K]edit keywords / [S]kip: ").strip().upper()

            if choice == "S":
                continue
            elif choice == "E":
                new_q = input("Enter new query: ").strip()
                if new_q:
                    entry["query"] = new_q
            elif choice == "K":
                new_kw = input("Enter keywords (comma-separated): ").strip()
                if new_kw:
                    entry["relevant_keywords"] = [k.strip() for k in new_kw.split(",")]

        golden_entries.append(entry)

    suffix   = "guided" if args.guided else "auto"
    out_path = Path(config["RESULTS_DIR"]) / f"golden_dataset_{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(golden_entries, f, indent=2)

    logger.info("Saved %d entries to %s", len(golden_entries), out_path)
    print(f"\n✅ Golden dataset saved: {out_path}")


if __name__ == "__main__":
    main()
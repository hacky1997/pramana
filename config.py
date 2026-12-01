"""
config.py - Centralised, hardcoded configuration for the Legal RAG project.

Use this file as an ALTERNATIVE to .env when you don't want a dotenv setup.
Import it in any module:
    from config import CONFIG

All paths are relative to the project root (wherever you run main.py from).
"""

import os
import torch

def _detect_device() -> str:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


CONFIG = {
    # ── Folders ────────────────────────────────────────────────────────────
    "CORPUS_DIR": "legal_corpus",
    "VECTOR_DB_DIR": "vector_db",
    "RESULTS_DIR": "results",

    # ── Models ─────────────────────────────────────────────────────────────
    "EMBEDDING_MODEL": "nlpaueb/legal-bert-base-uncased",
    "GENERATION_MODEL": r"C:\Users\gotze\OneDrive2\OneDrive\Desktop\AGENTIC RAG CODE\Qwen2.5-1.5B-Instruct",
    # GROQ_API_KEY: set via .env / environment only - never hardcode secrets.

    # ── ChromaDB ───────────────────────────────────────────────────────────
    "CHROMA_COLLECTION_NAME": "legal_rag_collection",

    # ── Device ─────────────────────────────────────────────────────────────
    "DEVICE": "auto",

    # ── Web Search Configuration ───────────────────────────────────────────
    # FIX (Step 4): All web search knobs are now centralised here instead
    # of being hardcoded inside graph.py. Change these without touching
    # any node logic.
    "WEB_SEARCH_NUM_RESULTS": 5,       # how many URLs Google returns
    "WEB_SEARCH_TIMEOUT": 8,           # per-URL request timeout in seconds
    "WEB_CHUNK_MAX_CHARS": 3000,       # max characters extracted per page
    "WEB_CHUNK_MIN_CHARS": 150,        # pages below this are skipped
    "WEB_CHUNK_SCORE": 0.75,           # blended score assigned to web chunks
    "MAX_REWRITE_LOOPS": 2,            # max rewrite retries before web search
}

# Resolve "auto" device at import time
if CONFIG["DEVICE"] == "auto":
    try:
        CONFIG["DEVICE"] = _detect_device()
    except Exception:
        CONFIG["DEVICE"] = "cpu"


def get_config() -> dict:
    """Return the configuration dictionary.

    Returns:
        dict: CONFIG with all keys resolved.
    """
    return CONFIG.copy()
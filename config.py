"""
config.py - the single source of configuration for the Legal RAG project.

Precedence: process environment > .env file > defaults below.
Every module (CLI, web server, ingestion, experiments) gets its config from
``get_config()``; nothing else reads environment variables directly.

The repo must boot with an empty .env:
  * no GROQ_API_KEY and no local model  -> mock LLM provider (clearly labelled)
  * no vector DB                         -> empty collection, retrieval returns []
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict

from dotenv import load_dotenv


def _detect_device() -> str:
    """Auto-detect the best available torch device."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# key -> (default, caster). Secrets default to "" and must come from the environment.
_SCHEMA: Dict[str, tuple[Any, Callable[[str], Any]]] = {
    # ── Folders ───────────────────────────────────────────────────────────
    "CORPUS_DIR": ("legal_corpus", str),
    "VECTOR_DB_DIR": ("vector_db", str),
    "RESULTS_DIR": ("results", str),
    # ── Embeddings / vector DB ────────────────────────────────────────────
    "EMBEDDING_MODEL": ("nlpaueb/legal-bert-base-uncased", str),
    "CHROMA_COLLECTION_NAME": ("legal_rag_collection", str),
    "DEVICE": ("auto", str),
    # ── LLM provider ──────────────────────────────────────────────────────
    # DECISION: "auto" = Groq if GROQ_API_KEY is set, else local Qwen if the
    # folder exists, else the mock provider. Keeps a fresh clone bootable.
    "LLM_PROVIDER": ("auto", str),
    "GROQ_API_KEY": ("", str),
    # DECISION: a non-reasoning chat model. Agent control calls (routing, grading)
    # use 4-8 token budgets; reasoning models (e.g. openai/gpt-oss-*) spend those
    # on hidden reasoning and return empty content.
    "GROQ_MODEL": ("qwen/qwen3.8-27b", str),
    "GROQ_TIMEOUT": (60.0, float),
    "LOCAL_QWEN_MODEL_DIR": ("./Qwen2.5-1.5B-Instruct", str),
    "MAX_NEW_TOKENS": (512, int),
    "TEMPERATURE": (0.0, float),
    "MAX_CONTEXT_CHARS": (12000, int),
    "MAX_INPUT_TOKENS": (8192, int),
    # ── Retrieval ─────────────────────────────────────────────────────────
    "TOP_K": (5, int),
    "HYBRID_ALPHA": (0.6, float),
    "GENERATOR_TOP_N": (5, int),
    "EXACT_REF_BOOST": (0.15, float),
    "CHUNK_SIZE": (256, int),
    "CHUNK_OVERLAP": (32, int),
    "CHUNKING_STRATEGY": ("recursive", str),
    # ── Agent loop ────────────────────────────────────────────────────────
    "MAX_REWRITE_LOOPS": (2, int),
    # ── Web search ────────────────────────────────────────────────────────
    "WEB_SEARCH_ENABLED": (True, _to_bool),
    "WEB_SEARCH_NUM_RESULTS": (5, int),
    "WEB_SEARCH_TIMEOUT": (8, int),
    "WEB_MAX_RESPONSE_BYTES": (2_000_000, int),
    "WEB_CHUNK_MAX_CHARS": (3000, int),
    "WEB_CHUNK_MIN_CHARS": (150, int),
    # ── Memory ────────────────────────────────────────────────────────────
    "MEMORY_DB_PATH": ("memory/memory.db", str),
    "MEMORY_PROFILE_ID": ("default", str),
    "MEMORY_RECENT_TURNS": (4, int),
    "MEMORY_ENABLED": (True, _to_bool),
    # ── Server / API ──────────────────────────────────────────────────────
    "HOST": ("127.0.0.1", str),
    "PORT": (8080, int),
    "MAX_QUERY_CHARS": (2000, int),
    "MAX_TOP_K": (20, int),
    "LOG_LEVEL": ("INFO", str),
}

# Older .env files used these names for the same settings.
_ALIASES: Dict[str, tuple[str, ...]] = {
    "VECTOR_DB_DIR": ("CHROMA_DB_DIR",),
    "LOCAL_QWEN_MODEL_DIR": ("GENERATION_MODEL", "GENAI_MODEL"),
}


def get_config() -> Dict[str, Any]:
    """Build a fresh, fully-typed configuration dict."""
    load_dotenv(override=False)

    config: Dict[str, Any] = {}
    for key, (default, caster) in _SCHEMA.items():
        raw = os.getenv(key)
        if raw is None or not raw.strip():
            for alias in _ALIASES.get(key, ()):
                alt = os.getenv(alias)
                if alt is not None and alt.strip():
                    raw = alt
                    break
        if raw is None or not raw.strip():
            config[key] = default
            continue
        try:
            config[key] = caster(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid value for {key}={raw!r}: {exc}") from exc

    if config["DEVICE"] == "auto":
        config["DEVICE"] = _detect_device()

    # Backwards-compatible aliases still read by older modules.
    config["CHROMA_DB_DIR"] = config["VECTOR_DB_DIR"]
    config["GENERATION_MODEL"] = config["LOCAL_QWEN_MODEL_DIR"]
    return config

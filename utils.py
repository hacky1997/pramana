"""
utils.py - Core utility module for the Legal RAG project.

Provides: configuration loading, logging setup, directory management,
file reading (PDF/TXT/MD/DOCX), corpus file listing, and results saving.
All other modules import from this file.
"""

import logging
import os
import re
from pathlib import Path
from typing import List
import sys

import pandas as pd
from dotenv import load_dotenv


# ─────────────────────────── configuration ───────────────────────────────────

def load_env() -> dict:
    """Load configuration from .env if it exists, else fall back to config.py.

    Returns:
        dict: Configuration keys: CORPUS_DIR, VECTOR_DB_DIR, RESULTS_DIR,
              EMBEDDING_MODEL, GENERATION_MODEL, CHROMA_COLLECTION_NAME, DEVICE.
    """
    # Try loading .env first (optional)
    load_dotenv(override=False)

    # Check if .env actually set anything meaningful
    corpus_from_env = os.getenv("CORPUS_DIR")

    if corpus_from_env:
        # .env is present and has values - use it
        device_env = os.getenv("DEVICE", "auto")
    else:
        # No .env - fall back to config.py
        try:
            from config import CONFIG
            return CONFIG.copy()
        except ImportError:
            pass
        device_env = "auto"

    # Auto-detect device
    if device_env == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        except ImportError:
            device = "cpu"
    else:
        device = device_env

    return {
        "CORPUS_DIR":             os.getenv("CORPUS_DIR", "legal_corpus"),
        "VECTOR_DB_DIR":          os.getenv("VECTOR_DB_DIR", "vector_db"),
        "RESULTS_DIR":            os.getenv("RESULTS_DIR", "results"),
        "EMBEDDING_MODEL":        os.getenv("EMBEDDING_MODEL", "nlpaueb/legal-bert-base-uncased"),
        "GENERATION_MODEL":       os.getenv("GENERATION_MODEL", "microsoft/Phi-3-mini-4k-instruct"),
        "CHROMA_COLLECTION_NAME": os.getenv("CHROMA_COLLECTION_NAME", "legal_rag_collection"),
        "DEVICE":                 device,
    }


# ─────────────────────────── logging ─────────────────────────────────────────

# Custom stream to hijack rogue print() statements
class _LoggerWriter:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level

    def write(self, message):
        if message != '\n':  # Ignore empty line breaks from prints
            self.logger.log(self.level, message.rstrip())

    def flush(self):
        pass

    def isatty(self):
        # FIX: Tells third-party libraries (like HuggingFace) that 
        # this is a log file, not an interactive colored terminal.
        return False

def get_logger(name: str) -> logging.Logger:
    """
    Returns a logger that writes exclusively to server.log in the project root.
    Suppresses all terminal output.
    """
    logger = logging.getLogger(name)
    
    # Only configure if the logger doesn't already have handlers
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False

        # Resolve path to project root (assuming utils.py is in root)
        log_file = Path(__file__).parent / "server.log"

        # Create file handler in append mode
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        
        # Clean formatter with timestamp, level, module, and message
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

def setup_headless_logging():
    """
    Call this exactly once at server startup to redirect all sys.stdout and sys.stderr
    (including third-party prints and rich console outputs) into the log file.
    """
    root_logger = get_logger("SYSTEM")
    
    # Hijack standard output (print statements)
    sys.stdout = _LoggerWriter(root_logger, logging.INFO)
    
    # Hijack standard error (exceptions and tracebacks)
    sys.stderr = _LoggerWriter(root_logger, logging.ERROR)
    
    # Silence third-party loggers that might spam the terminal
    logging.getLogger("uvicorn.access").handlers = root_logger.handlers
    logging.getLogger("uvicorn.error").handlers = root_logger.handlers


# ─────────────────────────── directory management ────────────────────────────

def ensure_dirs(config: dict) -> None:
    """Create CORPUS_DIR, VECTOR_DB_DIR, and RESULTS_DIR if they don't exist.

    Args:
        config: Configuration dict from load_env().
    """
    logger = get_logger(__name__)
    for key in ("CORPUS_DIR", "VECTOR_DB_DIR", "RESULTS_DIR"):
        path = Path(config[key])
        path.mkdir(parents=True, exist_ok=True)
        logger.debug("Ensured directory exists: %s", path)


# ─────────────────────────── file reading ────────────────────────────────────

def read_file(path: str) -> str:
    """Read a .pdf, .txt, .md, or .docx file and return its text content.

    Strips excessive whitespace and normalises newlines.

    Args:
        path: Absolute or relative path to the file.

    Returns:
        str: Extracted and cleaned text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    logger = get_logger(__name__)
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = file_path.suffix.lower()

    if ext == ".pdf":
        text = _read_pdf(file_path)
    elif ext in (".txt", ".md"):
        text = file_path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx":
        text = _read_docx(file_path)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}' for file: {path}. "
            "Supported types: .pdf, .txt, .md, .docx"
        )

    text = _clean_text(text)
    logger.debug("Read %d chars from %s", len(text), file_path.name)
    return text


def _read_pdf(path: Path) -> str:
    """Extract text from a PDF using pdfminer.six."""
    from pdfminer.high_level import extract_text
    try:
        return extract_text(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF '{path}': {exc}") from exc


def _read_docx(path: Path) -> str:
    """Extract text from a DOCX file using python-docx."""
    from docx import Document
    try:
        doc = Document(str(path))
        paragraphs = [para.text for para in doc.paragraphs]
        return "\n".join(paragraphs)
    except Exception as exc:
        raise RuntimeError(f"Failed to read DOCX '{path}': {exc}") from exc


def _clean_text(text: str) -> str:
    """Strip excessive whitespace and normalise newlines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = text.strip()
    return text


# ─────────────────────────── corpus listing ──────────────────────────────────

def list_corpus_files(corpus_dir: str) -> List[str]:
    """Return all supported file paths under corpus_dir (recursive).

    Supported extensions: .pdf, .txt, .md, .docx

    Args:
        corpus_dir: Path to the corpus directory.

    Returns:
        List[str]: Sorted list of absolute file path strings.
    """
    logger = get_logger(__name__)
    supported = {".pdf", ".txt", ".md", ".docx"}
    corpus_path = Path(corpus_dir)

    if not corpus_path.exists():
        logger.warning("Corpus directory does not exist: %s", corpus_dir)
        return []

    files = sorted(
        str(p.resolve())
        for p in corpus_path.rglob("*")
        if p.is_file() and p.suffix.lower() in supported
    )
    logger.info("Found %d corpus files in %s", len(files), corpus_dir)
    return files


# ─────────────────────────── results saving ──────────────────────────────────

def save_results(df: pd.DataFrame, filename: str, results_dir: str) -> None:
    """Save a DataFrame as both CSV and XLSX to results_dir.

    Args:
        df: DataFrame to save.
        filename: Base filename without extension (e.g., "chunk_size_evaluation").
        results_dir: Directory to save files into.
    """
    logger = get_logger(__name__)
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    csv_path  = results_path / f"{filename}.csv"
    xlsx_path = results_path / f"{filename}.xlsx"

    df.to_csv(csv_path, index=False)
    logger.info("Saved CSV:  %s", csv_path)

    df.to_excel(xlsx_path, index=False)
    logger.info("Saved XLSX: %s", xlsx_path)

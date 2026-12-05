"""
File readers for corpus ingestion (.pdf, .txt, .md, .docx).
"""

from __future__ import annotations

import re
from pathlib import Path

from legal_rag.obs.logging import get_logger

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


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
        raise ValueError(f"Unsupported file type '{ext}' for file: {path}. Supported types: .pdf, .txt, .md, .docx")

    text = _clean_text(text)
    logger.debug("Read %d chars from %s", len(text), file_path.name)
    return text


def read_source_text(path: str) -> str:
    """The text that chunk offsets refer to.

    Plain text and Markdown are returned as stored (line endings normalised by Python, nothing
    else changed), so a chunk's (start, end) indexes the file a reader opens; whitespace cleaning
    would shift every offset. PDF and DOCX have no stable character positions of their own:
    their extracted, cleaned text is the reference."""
    file_path = Path(path)
    if file_path.suffix.lower() in (".txt", ".md"):
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return file_path.read_text(encoding="utf-8", errors="replace")
    return read_file(path)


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


def list_corpus_files(corpus_dir: str) -> list[str]:
    """Return all supported file paths under corpus_dir (recursive).

    Supported extensions: .pdf, .txt, .md, .docx

    Args:
        corpus_dir: Path to the corpus directory.

    Returns:
        List[str]: Sorted list of absolute file path strings.
    """
    logger = get_logger(__name__)
    supported = SUPPORTED_EXTENSIONS
    corpus_path = Path(corpus_dir)

    if not corpus_path.exists():
        logger.warning("Corpus directory does not exist: %s", corpus_dir)
        return []

    files = sorted(str(p.resolve()) for p in corpus_path.rglob("*") if p.is_file() and p.suffix.lower() in supported)
    logger.info("Found %d corpus files in %s", len(files), corpus_dir)
    return files

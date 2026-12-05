"""
ingest/chunking.py - Six distinct text chunking strategies for legal documents.

No LangChain. Each strategy exposes a uniform callable:
    chunk(text: str, chunk_size: int, chunk_overlap: int) -> List[str]

Strategies:
    fixed         - word-count sliding window
    recursive     - hierarchical separator-based splitting
    sentence      - NLTK sentence tokenisation with word-count grouping
    semantic      - cosine-similarity-based sentence merging (TF-IDF fallback)
    page_aware    - paragraph/page boundary aware splitting
    llm_boundary  - heuristic detection of section/article/clause boundaries

Usage:
    from legal_rag.ingest.chunking import get_chunker
    chunker = get_chunker("recursive")
    chunks = chunker(text, chunk_size=256, chunk_overlap=32)
"""

import logging
import re
from collections.abc import Callable

import numpy as np

logger = logging.getLogger(__name__)

CHUNKING_STRATEGIES: list[str] = ["fixed", "recursive", "sentence", "semantic", "page_aware", "llm_boundary"]

# ─────────────────────────────────────────────────────────────────────────────
# Legal structure preservation
# ─────────────────────────────────────────────────────────────────────────────


_HEADING_RE = re.compile(
    r"^(?=(?:(?:SECTION|Section|ARTICLE|Article|CHAPTER|Chapter|PART|Part|ORDER|Order|SCHEDULE|Schedule|CASE)\b"
    r"|\*\*Case Name:\*\*)[^\n]{0,120}$)",
    re.MULTILINE,
)


def preserve_legal_structure(text: str) -> str:
    """Put a paragraph break before structural headings so splitters cut there.

    Only lines that *start* with a heading word (SECTION 3: ..., CHAPTER IV,
    CASE 2: ..., **Case Name:** ...) are affected, and the text itself is never
    changed. Inline references ("under Section 420 of the IPC") are left alone -
    splitting there would cut sentences in half.
    """
    if not text or not text.strip():
        return text
    processed = _HEADING_RE.sub("\n", text)
    return re.sub(r"\n{3,}", "\n\n", processed).strip()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fixed-size (word count sliding window)
# ─────────────────────────────────────────────────────────────────────────────


def chunk_fixed_size(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text by word count with a sliding window and overlap.

    Args:
        text:         Input text string.
        chunk_size:   Maximum words per chunk.
        chunk_overlap: Number of words to carry over to the next chunk.

    Returns:
        List[str] of text chunks.
    """
    text = preserve_legal_structure(text)
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk = " ".join(chunk_words).strip()
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break

    logger.debug("fixed_size: %d chunks from %d words", len(chunks), len(words))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 2. Recursive character splitting (no LangChain)
# ─────────────────────────────────────────────────────────────────────────────


def chunk_recursive_character(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursively split text using a hierarchy of separators.

    Tries separators in order: [\"\\n\\n\", \"\\n\", \". \", \" \", \"\"].
    Any piece still exceeding chunk_size is recursively split with the next separator.

    Args:
        text:         Input text string.
        chunk_size:   Target maximum words per chunk.
        chunk_overlap: Words carried over (applied at final merge stage).

    Returns:
        List[str] of chunks.
    """
    text = preserve_legal_structure(text)

    separators = [
        "\n\nSECTION ",
        "\n\nARTICLE ",
        "\n\nCLAUSE ",
        "\n\nCHAPTER ",
        "\n\nPART ",
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ]
    chunks = _recursive_split(text, chunk_size, chunk_overlap, separators)
    result = _merge_small_chunks(chunks, chunk_size, chunk_overlap)
    logger.debug("recursive_character: %d chunks", len(result))
    return result


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int, separators: list[str]) -> list[str]:
    if not text.strip():
        return []

    # Count words
    if len(text.split()) <= chunk_size:
        return [text.strip()]

    if not separators:
        # Hard split by word count
        return chunk_fixed_size(text, chunk_size, chunk_overlap)

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        # Fallback: character-level split by chunk_size*6 chars
        char_size = chunk_size * 6
        pieces = [text[i : i + char_size] for i in range(0, len(text), char_size)]
    else:
        pieces = text.split(sep)
        # Re-attach separator (except the last piece) for context preservation
        if sep not in (" ", ""):
            pieces = [p + sep for p in pieces[:-1]] + [pieces[-1]]

    result = []
    for piece in pieces:
        if not piece.strip():
            continue
        if len(piece.split()) > chunk_size:
            result.extend(_recursive_split(piece, chunk_size, chunk_overlap, remaining_seps))
        else:
            result.append(piece.strip())

    return result


def _merge_small_chunks(chunks: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Merge adjacent small chunks to approach the target chunk_size."""
    merged = []
    buffer = []
    buffer_words = 0

    for chunk in chunks:
        words = len(chunk.split())
        if buffer_words + words > chunk_size and buffer:
            merged.append(" ".join(buffer))
            # Overlap: keep last chunk_overlap words
            if chunk_overlap > 0:
                overlap_words = " ".join(" ".join(buffer).split()[-chunk_overlap:])
                buffer = [overlap_words, chunk]
                buffer_words = len(overlap_words.split()) + words
            else:
                buffer = [chunk]
                buffer_words = words
        else:
            buffer.append(chunk)
            buffer_words += words

    if buffer:
        merged.append(" ".join(buffer))

    return [c.strip() for c in merged if c.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sentence-based chunking (NLTK)
# ─────────────────────────────────────────────────────────────────────────────


def chunk_sentence(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Group sentences into chunks by word count using NLTK sent_tokenize.

    Args:
        text:         Input text.
        chunk_size:   Target max words per chunk.
        chunk_overlap: Number of words to carry over from previous chunk.

    Returns:
        List[str] of chunks.
    """
    text = preserve_legal_structure(text)

    try:
        import nltk

        try:
            sentences = nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            sentences = nltk.sent_tokenize(text)
    except ImportError:
        # Fallback: split on ". "
        sentences = re.split(r"(?<=[.!?])\s+", text)

    if not sentences:
        return []

    chunks = []
    current_sents = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current_words + sent_words > chunk_size and current_sents:
            chunks.append(" ".join(current_sents).strip())
            # Overlap: carry last chunk_overlap words
            if chunk_overlap > 0:
                carried = " ".join(" ".join(current_sents).split()[-chunk_overlap:])
                current_sents = [carried, sent]
                current_words = len(carried.split()) + sent_words
            else:
                current_sents = [sent]
                current_words = sent_words
        else:
            current_sents.append(sent)
            current_words += sent_words

    if current_sents:
        chunks.append(" ".join(current_sents).strip())

    logger.debug("sentence: %d chunks from %d sentences", len(chunks), len(sentences))
    return [c for c in chunks if c.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Semantic chunking (cosine similarity between adjacent sentences)
# ─────────────────────────────────────────────────────────────────────────────


def chunk_semantic(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    embed_fn: Callable | None = None,
) -> list[str]:
    """Merge sentences by semantic similarity, then enforce chunk_size.

    Uses embed_fn for embeddings if provided, otherwise falls back to TF-IDF
    cosine similarity via sklearn. Adjacent sentences with similarity >= 0.85
    are merged into the same chunk.

    Args:
        text:         Input text.
        chunk_size:   Max words per chunk after similarity merging.
        chunk_overlap: Carried-over words between chunks.
        embed_fn:     Optional callable: List[str] -> np.ndarray of shape [N, D].
                      If None, TF-IDF cosine similarity is used.

    Returns:
        List[str] of semantically coherent chunks.
    """
    text = preserve_legal_structure(text)
    try:
        import nltk

        try:
            sentences = nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            sentences = nltk.sent_tokenize(text)
    except ImportError:
        sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) <= 1:
        return [text.strip()] if text.strip() else []

    # Compute pairwise similarities between adjacent sentences
    similarities = _compute_sentence_similarities(sentences, embed_fn)

    SIMILARITY_THRESHOLD = 0.85
    groups: list[list[str]] = []
    current_group = [sentences[0]]

    for i, sim in enumerate(similarities):
        if sim >= SIMILARITY_THRESHOLD:
            current_group.append(sentences[i + 1])
        else:
            groups.append(current_group)
            current_group = [sentences[i + 1]]
    groups.append(current_group)

    # Enforce chunk_size: split oversized groups
    final_chunks = []
    for group in groups:
        group_text = " ".join(group)
        if len(group_text.split()) > chunk_size:
            sub = chunk_recursive_character(group_text, chunk_size, chunk_overlap)
            final_chunks.extend(sub)
        else:
            final_chunks.append(group_text.strip())

    logger.debug("semantic: %d chunks", len(final_chunks))
    return [c for c in final_chunks if c.strip()]


def _compute_sentence_similarities(sentences: list[str], embed_fn: Callable | None) -> list[float]:
    """Return list of cosine similarities between adjacent sentence pairs."""
    if embed_fn is not None:
        embeddings = embed_fn(sentences)
        sims = []
        for i in range(len(sentences) - 1):
            a, b = embeddings[i], embeddings[i + 1]
            sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            sims.append(sim)
        return sims

    # TF-IDF fallback
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(min_df=1)
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sims = []
        for i in range(len(sentences) - 1):
            sim = cosine_similarity(tfidf_matrix[i], tfidf_matrix[i + 1])[0][0]
            sims.append(float(sim))
        return sims
    except ValueError:
        return [0.0] * (len(sentences) - 1)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Page/paragraph-aware chunking
# ─────────────────────────────────────────────────────────────────────────────


def chunk_page_aware(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Treat double-newline blocks as pages/sections and merge or split accordingly.

    - Keeps whole pages as chunks when they fit within chunk_size.
    - Splits oversized pages using chunk_recursive_character.
    - Merges undersized adjacent pages into a single chunk.

    Args:
        text:         Input text.
        chunk_size:   Target max words per chunk.
        chunk_overlap: Overlap words between chunks.

    Returns:
        List[str] of page-boundary-respecting chunks.
    """
    text = preserve_legal_structure(text)
    pages = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not pages:
        return []

    result_chunks = []
    buffer = []
    buffer_words = 0

    for page in pages:
        page_words = len(page.split())

        if page_words > chunk_size:
            # Flush buffer first
            if buffer:
                result_chunks.append("\n\n".join(buffer))
                buffer, buffer_words = [], 0
            # Split the oversized page
            sub_chunks = chunk_recursive_character(page, chunk_size, chunk_overlap)
            result_chunks.extend(sub_chunks)
        elif buffer_words + page_words > chunk_size:
            # Flush buffer
            result_chunks.append("\n\n".join(buffer))
            if chunk_overlap > 0:
                overlap_text = " ".join(" ".join(buffer).split()[-chunk_overlap:])
                buffer = [overlap_text, page]
                buffer_words = len(overlap_text.split()) + page_words
            else:
                buffer = [page]
                buffer_words = page_words
        else:
            buffer.append(page)
            buffer_words += page_words

    if buffer:
        result_chunks.append("\n\n".join(buffer))

    logger.debug("page_aware: %d chunks from %d pages", len(result_chunks), len(pages))
    return [c for c in result_chunks if c.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 6. LLM boundary (heuristic section/clause detection)
# ─────────────────────────────────────────────────────────────────────────────

# Patterns that indicate a legal document boundary (section headers, article titles, etc.)
_BOUNDARY_PATTERNS = [
    re.compile(r"^\s*(?:SECTION|ARTICLE|CLAUSE|SCHEDULE|ANNEX|APPENDIX)\s+[\w\d]+", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\d+\.\d*\s+\w", re.MULTILINE),  # 1.1 Title
    re.compile(r"^\s*\d+\.\s+[A-Z]", re.MULTILINE),  # 1. TITLE
    re.compile(r"^\s*[IVXivx]+\.\s+\w", re.MULTILINE),  # I. Title
    re.compile(r"^\s*\([a-z]\)\s+\w", re.MULTILINE),  # (a) clause
]

_SHORT_TITLE_PATTERN = re.compile(r"^[A-Z][A-Z\s\-]{3,60}$", re.MULTILINE)


def chunk_llm_boundary(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Heuristic section/clause boundary-based chunking.

    Detects boundaries via ALL-CAPS titles, Title Case short lines, and legal
    section numbering patterns. Splits at those boundaries, then enforces
    chunk_size using chunk_recursive_character.

    Args:
        text:         Input text.
        chunk_size:   Max words per chunk after boundary splitting.
        chunk_overlap: Overlap words between chunks.

    Returns:
        List[str] of section-boundary-respecting chunks.
    """
    text = preserve_legal_structure(text)
    lines = text.splitlines(keepends=True)
    boundary_indices = {0}

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        # Short ALL-CAPS title
        if _SHORT_TITLE_PATTERN.match(stripped) and len(stripped.split()) <= 8:
            boundary_indices.add(i)
            continue
        # Legal section patterns
        for pat in _BOUNDARY_PATTERNS:
            if pat.match(stripped):
                boundary_indices.add(i)
                break

    sorted_boundaries = sorted(boundary_indices)
    sections = []
    for idx, start in enumerate(sorted_boundaries):
        end = sorted_boundaries[idx + 1] if idx + 1 < len(sorted_boundaries) else len(lines)
        section_text = "".join(lines[start:end]).strip()
        if section_text:
            sections.append(section_text)

    # Enforce chunk_size
    result = []
    for section in sections:
        if len(section.split()) > chunk_size:
            result.extend(chunk_recursive_character(section, chunk_size, chunk_overlap))
        else:
            result.append(section)

    # Merge undersized sections
    result = _merge_small_chunks(result, chunk_size, chunk_overlap)

    logger.debug("llm_boundary: %d chunks", len(result))
    return [c for c in result if c.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Offsets: where each chunk sits in the source text
# ─────────────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"\S+")


def align_chunks(text: str, chunks: list[str]) -> list[tuple[int, int] | None]:
    """The (start, end) character span of each chunk in ``text``, or None where it cannot be placed.

    Every strategy keeps the source's words, in order, and only changes the whitespace between
    them (heading breaks, space-joined merges, overlap). So a chunk is located by its word
    sequence, and ``text[start:end]`` is the verbatim source passage - original line breaks
    included - that a citation can point to. Chunks advance through the text; with overlap the
    next chunk starts inside the previous one, so the search resumes just after the previous
    chunk's start. A chunk whose words were altered (a mid-word character split of a run with no
    whitespace) gets None and is indexed as before, without offsets.
    """
    import bisect

    tokens = [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    words = [text[a:b] for a, b in tokens]
    positions: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        positions.setdefault(w, []).append(i)

    def find(seq: list[str], lo: int) -> int | None:
        cands = positions.get(seq[0], [])
        for p in cands[bisect.bisect_left(cands, lo) :]:
            if words[p : p + len(seq)] == seq:
                return p
        return None

    spans: list[tuple[int, int] | None] = []
    lo = 0
    for chunk in chunks:
        seq = chunk.split()
        if not seq:
            spans.append(None)
            continue
        p = find(seq, lo)
        if p is None:
            p = find(seq, 0)  # out of order (a strategy that reorders): search the whole text
        if p is None:
            spans.append(None)
            continue
        spans.append((tokens[p][0], tokens[p + len(seq) - 1][1]))
        lo = p + 1
    return spans


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

_STRATEGY_MAP: dict = {
    "fixed": chunk_fixed_size,
    "recursive": chunk_recursive_character,
    "sentence": chunk_sentence,
    "semantic": chunk_semantic,
    "page_aware": chunk_page_aware,
    "llm_boundary": chunk_llm_boundary,
}


def get_chunker(strategy_name: str) -> Callable:
    """Return the chunking function corresponding to strategy_name.

    Args:
        strategy_name: One of CHUNKING_STRATEGIES.

    Returns:
        Callable with signature: chunk(text, chunk_size, chunk_overlap) -> List[str]

    Raises:
        ValueError: If strategy_name is not recognised.
    """
    if strategy_name not in _STRATEGY_MAP:
        raise ValueError(f"Unknown chunking strategy '{strategy_name}'. Valid strategies: {CHUNKING_STRATEGIES}")
    return _STRATEGY_MAP[strategy_name]

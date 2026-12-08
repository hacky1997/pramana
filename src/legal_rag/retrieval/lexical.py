"""
Lexical index and document catalogue: one SQLite FTS5 sidecar per index version.

Why: the vector store answers "what is semantically close"; legal questions also need "where do
these exact words occur", party names, defined terms, section numbers, over the *whole*
corpus, not just the dense top 30 (review finding F3). And many operations need to know the
documents (which exist, their type, title, chunk count) without reading every chunk (F5).

    chunks     FTS5 (porter stemming) over every chunk's text, with its id, source, doc_type
               and metadata; BM25 ranking via SQLite's bm25().
    docs       one row per document: type, title (from the file name), opening text, chunk count,
               and a dense "card" embedding (title + opening text) for finding a document a
               question names.
    docs_fts   FTS5 over title + opening text.

The sidecar lives next to the vector store (``VECTOR_DB_DIR/<version>.lexical.sqlite``), is
written by the same ingest under the same writer lock, and is rebuilt from the vector store if
it is missing or its chunk count disagrees, so it can never silently drift.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from legal_rag.obs.logging import get_logger

logger = get_logger(__name__)

# Function words that carry no retrieval signal; dropping them keeps FTS OR-queries short.
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "must",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "upon",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_DOC_META = ("doc_hash", "uploaded_by", "ingested_at")  # document-level fields kept in the catalogue
# Bump when the tables change: a sidecar with another layout is dropped and rebuilt from the vector store.
LEXICAL_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    text, chunk_id UNINDEXED, source UNINDEXED, doc_type UNINDEXED, meta UNINDEXED, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS docs(
    source TEXT PRIMARY KEY, doc_type TEXT, title TEXT, head TEXT, chunks INTEGER, card BLOB, meta TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    title, head, source UNINDEXED, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS build(key TEXT PRIMARY KEY, value TEXT);
"""


def fts_query(text: str, max_terms: int) -> str:
    """An FTS5 OR-query of the distinct content words of ``text`` (each quoted, so no FTS syntax
    from user input is ever interpreted)."""
    seen: dict[str, None] = {}
    for t in _TOKEN_RE.findall(text.lower()):
        if t not in _STOP and (len(t) > 1 or t.isdigit()):
            seen.setdefault(t, None)
    return " OR ".join(f'"{t}"' for t in list(seen)[:max_terms])


def title_of(source: str) -> str:
    """A document's title from its file name: 'maud/Leaf Group Ltd._Graham Holdings.txt' ->
    'Leaf Group Ltd. Graham Holdings'."""
    stem = Path(source).stem
    return re.sub(r"\s+", " ", stem.replace("_", " ").replace("~", " ")).strip()


@dataclass(frozen=True)
class LexicalHit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float  # BM25 relevance, higher is better


class LexicalIndex:
    def __init__(self, path: str | Path | None, *, head_chars: int, max_terms: int) -> None:
        """``path`` None: an in-memory index (tests, ephemeral collections)."""
        self.path = Path(path) if path else None
        self.head_chars = head_chars
        self.max_terms = max_terms
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path) if self.path else ":memory:", check_same_thread=False, timeout=30)
        if self.path:
            self._db.execute("PRAGMA journal_mode=WAL")  # the server reads while the ingest worker writes
        if int(self._db.execute("PRAGMA user_version").fetchone()[0]) != LEXICAL_SCHEMA_VERSION:
            # Another layout (or a new file): start empty; open_lexical then rebuilds from the vector store.
            self._db.executescript(
                "DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS docs; DROP TABLE IF EXISTS docs_fts;"
            )
            self._db.execute(f"PRAGMA user_version = {LEXICAL_SCHEMA_VERSION}")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self._cards: tuple[list[str], list[str], np.ndarray] | None = None

    # ── writes ────────────────────────────────────────────────────────────

    def replace_document(self, source: str, rows: Sequence[tuple[str, str, dict[str, Any]]]) -> None:
        """Set a document's chunks (id, text, metadata), all of them, in chunk order."""
        rows = sorted(rows, key=lambda r: int(r[2].get("chunk_index", 0)))
        doc_type = str(rows[0][2].get("doc_type", "")) if rows else ""
        head = rows[0][1][: self.head_chars] if rows else ""
        with self._lock, self._db:
            self._db.execute("DELETE FROM chunks WHERE source = ?", (source,))
            self._db.execute("DELETE FROM docs_fts WHERE source = ?", (source,))
            self._db.execute("DELETE FROM docs WHERE source = ?", (source,))
            if not rows:
                self._cards = None
                return
            self._db.executemany(
                "INSERT INTO chunks(text, chunk_id, source, doc_type, meta) VALUES (?, ?, ?, ?, ?)",
                [(text, cid, source, str(meta.get("doc_type", "")), json.dumps(meta)) for cid, text, meta in rows],
            )
            first = {k: rows[0][2][k] for k in _DOC_META if rows[0][2].get(k)}  # provenance, from the first chunk
            self._db.execute(
                "INSERT INTO docs(source, doc_type, title, head, chunks, card, meta) VALUES (?, ?, ?, ?, ?, NULL, ?)",
                (source, doc_type, title_of(source), head, len(rows), json.dumps(first)),
            )
            self._db.execute(
                "INSERT INTO docs_fts(title, head, source) VALUES (?, ?, ?)", (title_of(source), head, source)
            )
            self._cards = None

    def delete_document(self, source: str) -> None:
        self.replace_document(source, [])

    def embed_cards(self, embedder: Any) -> int:
        """Compute the dense card of every document that has none. Returns how many."""
        with self._lock:
            todo = self._db.execute("SELECT source, title, head FROM docs WHERE card IS NULL").fetchall()
        if not todo:
            return 0
        vecs = embedder.embed_documents([f"{title}\n{head}" for _, title, head in todo])
        with self._lock, self._db:
            self._db.executemany(
                "UPDATE docs SET card = ? WHERE source = ?",
                [(np.asarray(v, dtype=np.float32).tobytes(), src) for (src, _, _), v in zip(todo, vecs, strict=True)],
            )
            self._cards = None
        return len(todo)

    def rebuild(self, rows: Iterable[tuple[str, str | None, dict[str, Any]]], embedder: Any) -> None:
        """Replace everything with ``rows`` (id, text, metadata), e.g. a scan of the vector store."""
        by_source: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
        for cid, text, meta in rows:
            by_source[str(meta.get("source", ""))].append((cid, text or "", meta))
        with self._lock, self._db:
            for table in ("chunks", "docs", "docs_fts"):
                self._db.execute(f"DELETE FROM {table}")  # noqa: S608 (fixed table names)
        for source, doc_rows in by_source.items():
            self.replace_document(source, doc_rows)
        with self._lock:
            self._record_build()
        self.embed_cards(embedder)

    def _record_build(self) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO build(key, value) VALUES ('head_chars', ?)", (str(self.head_chars),)
            )

    # ── reads ─────────────────────────────────────────────────────────────

    def built_head_chars(self) -> int | None:
        """The ``head_chars`` the stored document heads and cards were built with (None: unknown,
        a sidecar from before this was recorded)."""
        with self._lock:
            row = self._db.execute("SELECT value FROM build WHERE key = 'head_chars'").fetchone()
        return int(row[0]) if row else None

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def documents(self) -> list[dict[str, Any]]:
        """The catalogue: every document with its type, title, chunk count and provenance."""
        with self._lock:
            rows = self._db.execute("SELECT source, doc_type, title, chunks, meta FROM docs ORDER BY source").fetchall()
        return [{"source": s, "doc_type": t, "title": ti, "chunks": n, **json.loads(m or "{}")}
                for s, t, ti, n, m in rows]  # fmt: skip

    def search(
        self, query: str, k: int, *, sources: Sequence[str] | None = None, doc_types: Sequence[str] | None = None
    ) -> list[LexicalHit]:
        """Top-k chunks by BM25 over the whole index (or within ``sources`` / ``doc_types``)."""
        q = fts_query(query, self.max_terms)
        if not q or k <= 0:
            return []
        sql = "SELECT chunk_id, text, meta, bm25(chunks) AS s FROM chunks WHERE chunks MATCH ?"
        args: list[Any] = [q]
        for col, values in (("source", sources), ("doc_type", doc_types)):
            if values:
                sql += f" AND {col} IN ({','.join('?' * len(values))})"
                args.extend(values)
        sql += " ORDER BY s LIMIT ?"
        args.append(k)
        with self._lock:
            got = self._db.execute(sql, args).fetchall()
        return [LexicalHit(cid, text, json.loads(meta), -float(s)) for cid, text, meta, s in got]

    def first_chunks(self, sources: Sequence[str]) -> list[LexicalHit]:
        """The opening chunk of each document, in the order of ``sources`` (documents not in the
        index are skipped)."""
        if not sources:
            return []
        sql = "SELECT chunk_id, text, meta, source FROM chunks WHERE source IN "
        sql += f"({','.join('?' * len(sources))})"  # placeholders only; the values are bound
        with self._lock:
            rows = self._db.execute(sql, list(sources)).fetchall()
        first: dict[str, tuple[int, LexicalHit]] = {}
        for cid, text, meta, source in rows:
            m = json.loads(meta)
            start = int(m.get("start_char") or 0)
            if source not in first or start < first[source][0]:
                first[source] = (start, LexicalHit(cid, text, m, 0.0))
        return [first[s][1] for s in sources if s in first]

    def find_documents(self, query: str, k: int, *, doc_types: Sequence[str] | None = None) -> list[str]:
        """Documents whose title or opening text best match the query's words (BM25)."""
        q = fts_query(query, self.max_terms)
        if not q or k <= 0:
            return []
        sql = "SELECT docs_fts.source FROM docs_fts"
        args: list[Any] = []
        if doc_types:
            sql += (
                f" JOIN docs ON docs.source = docs_fts.source AND docs.doc_type IN ({','.join('?' * len(doc_types))})"
            )
            args.extend(doc_types)
        sql += " WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts, 4.0, 1.0) LIMIT ?"  # a title word counts 4x
        args += [q, k]
        with self._lock:
            return [r[0] for r in self._db.execute(sql, args).fetchall()]

    def cards(self) -> tuple[list[str], list[str], np.ndarray]:
        """(sources, doc_types, unit card vectors) of every document with a card."""
        if self._cards is None:
            with self._lock:
                rows = self._db.execute(
                    "SELECT source, doc_type, card FROM docs WHERE card IS NOT NULL ORDER BY source"
                ).fetchall()
            if rows:
                mat: np.ndarray = np.stack([np.frombuffer(c, dtype=np.float32) for _, _, c in rows])
                mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
            else:
                mat = np.zeros((0, 0), dtype=np.float32)
            self._cards = ([r[0] for r in rows], [r[1] for r in rows], mat)
        return self._cards

    def close(self) -> None:
        with self._lock:
            self._db.close()


def sync_documents(index: LexicalIndex, collection: Any, sources: Iterable[str], embedder: Any) -> None:
    """Bring these documents' rows in line with the vector store (removed if it has none)."""
    for source in sources:
        got = collection.get(where={"source": source}, include=["documents", "metadatas"])
        triples = zip(got["ids"], got["documents"] or [], got["metadatas"] or [], strict=True)
        rows = [(cid, doc or "", dict(meta or {})) for cid, doc, meta in triples]
        index.replace_document(source, rows)
    index.embed_cards(embedder)


def sidecar_path(vector_db_dir: str | Path, version: str) -> Path:
    return Path(vector_db_dir) / f"{version}.lexical.sqlite"


def open_lexical(config: Any, collection: Any, embedder: Any, *, persistent: bool = True) -> LexicalIndex:
    """The lexical sidecar of ``collection``, rebuilt from the vector store if it is missing or out
    of step (its chunk count differs). ``persistent`` False: in memory (ephemeral collections)."""
    from legal_rag.retrieval.store import scan

    path = sidecar_path(config.vector_db_dir, collection.name) if persistent else None
    index = LexicalIndex(path, head_chars=config.doc_head_chars, max_terms=config.lexical_max_terms)
    expected = int(collection.count())
    # Rebuilt when out of step with the vector store, or built with another DOC_HEAD_CHARS: document
    # heads and cards are stored, so a changed setting would otherwise have no effect at all.
    if index.count() != expected or index.built_head_chars() != config.doc_head_chars:
        logger.info("Building the lexical index for %s (%d chunks)", collection.name, expected)
        index.rebuild(scan(collection, ("documents", "metadatas")), embedder)
    else:
        index.embed_cards(embedder)
    return index

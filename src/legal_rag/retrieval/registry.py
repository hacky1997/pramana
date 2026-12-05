"""
Index versions and the active-index pointer (blue/green indexes behind an alias).

An index version is one Chroma collection built with one *fingerprint*: the embedding
model and its revision, the query prefix, the chunking parameters and the index schema.
Anything that changes the vectors or the chunks changes the fingerprint, and so gets a
new collection next to the live one instead of rewriting it in place.

``index_registry.json`` (in VECTOR_DB_DIR) records every version and which one is
*active*. Serving opens the active version; switching is one atomic file replace, and the
previous version stays on disk for rollback. Every write (ingest, build, promote, upload
jobs) holds the writer lock, so two writers can never interleave in one index.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.embeddings import QUERY_PREFIXES
from legal_rag.settings import Settings

logger = get_logger(__name__)

# Bump when chunk text or metadata produced for the same settings changes (reader, chunker,
# normalisation): every index then gets a new fingerprint and must be rebuilt.
# 2: chunks are verbatim source passages with start_char/end_char and doc_type (was: whitespace-
#    normalised text, no offsets).
INDEX_SCHEMA_VERSION = 2

REGISTRY_FILE = "index_registry.json"
LOCK_FILE = ".writer.lock"


class IndexBusyError(RuntimeError):
    """Another ingest/build/promote holds the writer lock for this VECTOR_DB_DIR."""


class IndexConfigError(RuntimeError):
    """The request does not fit the registry (unknown version, wrong status, mismatch)."""


def index_fingerprint(
    settings: Settings, *, strategy: str | None = None, chunk_size: int | None = None, overlap: int | None = None
) -> dict[str, Any]:
    """What determines an index's vectors and chunks. Needs no model load."""
    model = settings.embedding_model
    return {
        "embedding_model": model,
        "model_revision": settings.embedding_model_revision or "",
        "query_prefix": QUERY_PREFIXES.get(model, ""),
        "chunking_strategy": strategy or settings.chunking_strategy,
        "chunk_size": int(chunk_size or settings.chunk_size),
        "chunk_overlap": int(settings.chunk_overlap if overlap is None else overlap),
        "schema": INDEX_SCHEMA_VERSION,
    }


def fingerprint_id(fingerprint: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:8]


def version_name(base: str, fingerprint: dict[str, Any]) -> str:
    """'<base>--<model-slug>--<fingerprint id>', a valid Chroma collection name."""
    from legal_rag.retrieval.store import collection_name

    fp = fingerprint_id(fingerprint)
    return collection_name(base, fingerprint["embedding_model"])[: 512 - len(fp) - 2] + f"--{fp}"


def _now() -> str:
    return datetime.now(UTC).isoformat()  # microseconds: versions made in one second still order


# One lock object per lock file per process: a second FileLock on the same file in the same
# process would block on itself. The RLock lets one thread re-enter (promote → catch-up ingest).
_locks: dict[str, tuple[threading.RLock, Any]] = {}
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> tuple[threading.RLock, Any]:
    from filelock import FileLock

    key = str(path.resolve())
    with _locks_guard:
        if key not in _locks:
            _locks[key] = (threading.RLock(), FileLock(key, thread_local=False))
        return _locks[key]


class IndexRegistry:
    """The versions in one VECTOR_DB_DIR and the active pointer (a small JSON file)."""

    def __init__(self, db_dir: Path) -> None:
        self.db_dir = Path(db_dir)
        self.path = self.db_dir / REGISTRY_FILE

    # ── locking ──

    @contextmanager
    def writer(self, wait_s: float = 0.0) -> Iterator[None]:
        """Hold the writer lock (across processes). Raises IndexBusyError if another writer
        holds it for longer than ``wait_s``."""
        from filelock import Timeout

        self.db_dir.mkdir(parents=True, exist_ok=True)
        thread_lock, file_lock = _lock_for(self.db_dir / LOCK_FILE)
        busy = IndexBusyError(
            f"Another ingest, build or upload is writing to {self.db_dir}. Wait for it to finish "
            "(with the server running, add documents through its admin API)."
        )
        acquired = thread_lock.acquire(timeout=wait_s) if wait_s > 0 else thread_lock.acquire(blocking=False)
        if not acquired:
            raise busy
        try:
            try:
                file_lock.acquire(timeout=wait_s)
            except Timeout as exc:
                raise busy from exc
            try:
                yield
            finally:
                file_lock.release()
        finally:
            thread_lock.release()

    # ── reading ──

    def exists(self) -> bool:
        return self.path.exists()

    def mtime(self) -> float:
        try:
            return self.path.stat().st_mtime
        except FileNotFoundError:
            return 0.0

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"active": None, "history": [], "versions": {}}
        data: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        return data

    def active(self) -> str | None:
        name = self.load().get("active")
        return str(name) if name else None

    def get(self, name: str) -> dict[str, Any]:
        version = self.load()["versions"].get(name)
        if version is None:
            raise IndexConfigError(f"No index version {name!r}. See `legal-rag index list`.")
        return dict(version)

    # ── writing (callers hold the writer lock) ──

    def _save(self, data: dict[str, Any]) -> None:
        """Atomic: readers see the old file or the new one, never a partial write."""
        self.db_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.db_dir, prefix=".registry-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def add(self, name: str, fingerprint: dict[str, Any], *, status: str = "building", **extra: Any) -> None:
        data = self.load()
        entry = data["versions"].get(name) or {"name": name, "created_at": _now()}
        entry.update(fingerprint=fingerprint, fingerprint_id=fingerprint_id(fingerprint), status=status, **extra)
        data["versions"][name] = entry
        self._save(data)

    def update(self, name: str, **fields: Any) -> None:
        data = self.load()
        if name not in data["versions"]:
            raise IndexConfigError(f"No index version {name!r}.")
        data["versions"][name].update(fields)
        self._save(data)

    def activate(self, name: str, *, note: str = "") -> str | None:
        """Make ``name`` the active version; returns the one it replaced."""
        data = self.load()
        if name not in data["versions"]:
            raise IndexConfigError(f"No index version {name!r}.")
        previous = data.get("active")
        if previous == name:
            return name
        if previous and previous in data["versions"]:
            data["versions"][previous]["status"] = "ready"  # kept for rollback
        data["versions"][name].update(status="active", activated_at=_now(), activation_note=note)
        data["active"] = name
        data["history"] = [name] + [h for h in data.get("history", []) if h != name]
        self._save(data)
        logger.info("Active index: %s (was %s)", name, previous)
        return str(previous) if previous else None

    def remove(self, name: str) -> None:
        data = self.load()
        if data.get("active") == name:
            raise IndexConfigError("The active index version cannot be removed.")
        data["versions"].pop(name, None)
        data["history"] = [h for h in data.get("history", []) if h != name]
        self._save(data)

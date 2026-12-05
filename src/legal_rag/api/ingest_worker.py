"""
Background ingest jobs for the admin API: the server's single index writer.

Uploads and deletions are queued and run one at a time in one thread, under the index
writer lock (shared with the CLI), so parsing and embedding never block requests and two
writers never interleave. Jobs write to the active index version; documents added while
another version is being built reach it when it is promoted (catch-up from the corpus).
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.obs import metrics
from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings

logger = get_logger(__name__)


class QueueFullError(RuntimeError):
    """Too many pending jobs; the client should retry later."""


@dataclass
class Job:
    id: str
    kind: str  # "index" | "delete"
    document: str  # corpus-relative path
    submitted_by: str
    status: str = "queued"  # queued | running | done | failed
    submitted_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    finished_at: str | None = None
    index: str | None = None
    chunks_added: int = 0
    chunks_unchanged: int = 0
    chunks_removed: int = 0
    error: str | None = None

    def public(self) -> dict[str, Any]:
        return asdict(self)


class IngestWorker:
    def __init__(self, config_provider: Any) -> None:
        """``config_provider``: returns the current Settings (the service's, once loaded)."""
        self._config = config_provider
        self._queue: queue.Queue[Job] | None = None
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def _start(self, config: Settings) -> queue.Queue[Job]:
        with self._lock:
            if self._queue is None:
                self._queue = queue.Queue(maxsize=config.ingest_queue_size)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="ingest-worker", daemon=True)
                self._thread.start()
            return self._queue

    def submit(self, kind: str, document: str, submitted_by: str) -> Job:
        config: Settings = self._config()
        q = self._start(config)
        job = Job(uuid.uuid4().hex, kind, document, submitted_by)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > config.ingest_job_history:  # forget the oldest finished jobs
                oldest = next((k for k, j in self._jobs.items() if j.status in {"done", "failed"}), None)
                if oldest is None:
                    break
                self._jobs.pop(oldest)
        try:
            q.put_nowait(job)
        except queue.Full as exc:
            with self._lock:
                self._jobs.pop(job.id, None)
            raise QueueFullError(f"{config.ingest_queue_size} ingest jobs are already waiting") from exc
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """For tests and shutdown: True once every submitted job has finished."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if all(j.status in {"done", "failed"} for j in self._jobs.values()):
                    return True
            time.sleep(0.02)
        return False

    def _run(self) -> None:
        assert self._queue is not None
        while True:
            job = self._queue.get()
            job.status = "running"
            t0 = time.perf_counter()
            try:
                self._execute(job, self._config())
                job.status = "done"
            # Any failure belongs to this job only: report it on the job, keep the worker alive.
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
                logger.error("Ingest job %s (%s %s) failed: %s", job.id, job.kind, job.document, job.error)
            finally:
                job.finished_at = datetime.now(UTC).isoformat(timespec="seconds")
                metrics.INGEST_JOBS.labels(job.kind, job.status).inc()
                metrics.INGEST_SECONDS.labels(job.kind).observe(time.perf_counter() - t0)
                self._queue.task_done()

    @staticmethod
    def _execute(job: Job, config: Settings) -> None:
        from legal_rag.ingest.pipeline import delete_document, ingest_file, run_ingest
        from legal_rag.retrieval.lexical import open_lexical, sync_documents
        from legal_rag.retrieval.registry import IndexRegistry
        from legal_rag.retrieval.store import open_version, resolve_index

        registry = IndexRegistry(config.vector_db_dir)
        path = Path(config.corpus_dir) / job.document
        with registry.writer(wait_s=config.ingest_lock_wait_s):
            resolved = resolve_index(config)
            if resolved is None:
                if job.kind == "delete":
                    path.unlink(missing_ok=True)
                    return
                # Nothing indexed yet: index the whole corpus (this file included) as the first version.
                report = run_ingest(config, show_table=False)
                job.index = report.index if report else None
                return
            name, fingerprint = resolved
            embedder, collection = open_version(config, name, fingerprint)
            job.index = name
            if job.kind == "delete":
                path.unlink(missing_ok=True)
                job.chunks_removed = delete_document(collection, job.document)
            else:
                res = ingest_file(
                    collection, embedder, path, job.document, strategy=str(fingerprint["chunking_strategy"]),
                    chunk_size=int(fingerprint["chunk_size"]), overlap=int(fingerprint["chunk_overlap"]),
                    provenance={"uploaded_by": job.submitted_by}, doc_types=config.doc_types,
                    write_batch=config.ingest_write_batch,
                )  # fmt: skip
                if res.status in {"READ ERROR", "NO TEXT"}:
                    raise ValueError(f"{job.document}: {res.status.lower()}")
                job.chunks_added, job.chunks_unchanged, job.chunks_removed = res.ingested, res.skipped, res.removed
            lexical = open_lexical(config, collection, embedder)
            sync_documents(lexical, collection, [job.document], embedder)
            docs = len(lexical.documents())  # the catalogue, not a scan of every chunk
            lexical.close()
            registry.update(name, chunks=collection.count(), docs=docs,
                            last_ingest_at=datetime.now(UTC).isoformat(timespec="seconds"))  # fmt: skip

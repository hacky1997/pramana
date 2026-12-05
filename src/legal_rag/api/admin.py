"""
Admin API: add, replace and delete corpus documents; reload the index.

Off unless ADMIN_API_KEYS is set (every route answers 404, as if it did not exist). Admin
keys are separate from chat keys. Uploaded files are validated (extension, content
signature, size), stored under CORPUS_DIR/uploads with a sanitised name, and indexed by
the background ingest worker; the corpus folder stays the source of truth, so every index
version can be rebuilt or caught up from it.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from legal_rag.api.ingest_worker import IngestWorker, QueueFullError
from legal_rag.api.service import rag_service
from legal_rag.ingest.readers import SUPPORTED_EXTENSIONS
from legal_rag.obs import metrics
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.store import scan
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)

UPLOAD_DIR = "uploads"  # inside CORPUS_DIR
UPLOAD_PATH = "/admin/documents"
_CHUNK = 1 << 20

router = APIRouter(prefix="/admin", include_in_schema=False)
worker = IngestWorker(lambda: rag_service.config or get_settings())


def _config() -> Settings:
    return rag_service.config or get_settings()


def admin(request: Request) -> str:
    """The admin principal. 404 when admin is off, 401 for a missing or wrong key."""
    keys = _config().admin_key_list
    if not keys:
        raise HTTPException(status_code=404, detail="Not Found")
    auth = request.headers.get("authorization", "")
    presented = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    for valid in keys:
        if presented and hmac.compare_digest(presented.encode(), valid.encode()):
            return "admin:" + hashlib.sha256(valid.encode()).hexdigest()[:12]
    metrics.HTTP_REJECTS.labels("admin_auth").inc()
    raise HTTPException(status_code=401, detail="Missing or invalid admin key", headers={"WWW-Authenticate": "Bearer"})


def safe_filename(name: str) -> str:
    """A plain file name: no directories, no leading dots, only [A-Za-z0-9._-], bounded length."""
    base = re.split(r"[\\/]", name or "")[-1]
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:120] or "document"
    return f"{stem}{ext.lower()}"


def _content_matches(ext: str, head: bytes) -> bool:
    """The bytes look like the type the extension claims (no parser runs on a mislabelled file)."""
    if ext == ".pdf":
        return head.startswith(b"%PDF-")
    if ext == ".docx":
        return head.startswith(b"PK\x03\x04")  # a zip container
    try:  # .txt / .md: text, no NUL bytes
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.start >= len(head) - 3  # only a multi-byte character cut at the end of the sample
    return b"\x00" not in head


def _corpus_path(config: Settings, document: str) -> Path:
    """``document`` resolved inside the corpus folder; 400 for anything that escapes it."""
    root = Path(config.corpus_dir).resolve()
    path = (root / document).resolve()
    if not path.is_relative_to(root) or path == root:
        raise HTTPException(status_code=400, detail="Document path must be inside the corpus folder.")
    return path


def _enqueue(kind: str, document: str, who: str) -> dict[str, Any]:
    try:
        job = worker.submit(kind, document, who)
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "30"}) from exc
    return {"job_id": job.id, "status": job.status, "document": document}


@router.post("/documents", status_code=202)
def upload(file: UploadFile = File(...), who: str = Depends(admin)) -> JSONResponse:  # noqa: B008
    """Add or replace a document. 202 + a job id; 200 if the same content is already there."""
    config = _config()
    name = safe_filename(file.filename or "")
    ext = Path(name).suffix
    if ext not in SUPPORTED_EXTENSIONS:
        metrics.UPLOADS.labels("rejected_type").inc()
        raise HTTPException(
            status_code=415, detail=f"Unsupported type {ext!r}; allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    folder = Path(config.corpus_dir) / UPLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / f".staging-{uuid.uuid4().hex}"
    digest, size, head = hashlib.sha256(), 0, b""
    try:
        with staging.open("wb") as out:
            while block := file.file.read(_CHUNK):
                size += len(block)
                if size > config.max_upload_bytes:
                    metrics.UPLOADS.labels("rejected_size").inc()
                    raise HTTPException(status_code=413, detail="Document too large")
                if len(head) < 4096:
                    head += block[: 4096 - len(head)]
                digest.update(block)
                out.write(block)
        if size == 0 or not _content_matches(ext, head):
            metrics.UPLOADS.labels("rejected_content").inc()
            raise HTTPException(status_code=415, detail=f"The file's content is not a valid {ext} document.")
        target = folder / name
        document = target.relative_to(Path(config.corpus_dir)).as_posix()
        if target.exists() and _sha256(target) == digest.hexdigest():
            metrics.UPLOADS.labels("unchanged").inc()
            return JSONResponse({"status": "unchanged", "document": document}, status_code=200)
        os.replace(staging, target)  # atomic: the worker never reads a half-written file
    finally:
        staging.unlink(missing_ok=True)
    metrics.UPLOADS.labels("accepted").inc()
    logger.info("Document uploaded", extra={"document": document, "bytes": size, "by": who})
    return JSONResponse(_enqueue("index", document, who), status_code=202)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


@router.delete("/documents/{document:path}", status_code=202)
def delete(document: str, who: str = Depends(admin)) -> dict[str, Any]:
    """Remove a document from the corpus and the active index."""
    config = _config()
    path = _corpus_path(config, document)
    rel = path.relative_to(Path(config.corpus_dir).resolve()).as_posix()
    return _enqueue("delete", rel, who)


@router.get("/jobs/{job_id}")
def job_status(job_id: str, who: str = Depends(admin)) -> dict[str, Any]:
    job = worker.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job (finished jobs are kept for a while only).")
    return job.public()


@router.get("/documents")
def documents(who: str = Depends(admin)) -> dict[str, Any]:
    """Documents in the active index: chunks, content hash, who added them and when."""
    loaded = rag_service.current()
    collection = loaded.collection
    lexical = getattr(loaded.retriever, "lexical", None)
    if lexical is not None:  # the document catalogue: one row per document, no chunk scan
        listed = [{"document": d.pop("source"), **d} for d in lexical.documents()]
        return {"index": collection.name, "documents": listed}
    docs: dict[str, dict[str, Any]] = {}
    for _, _, meta in scan(collection):
        if not meta:
            continue
        d = docs.setdefault(str(meta.get("source")), {"document": meta.get("source"), "chunks": 0})
        d["chunks"] += 1
        for key in ("doc_hash", "uploaded_by", "ingested_at"):
            if meta.get(key):
                d[key] = meta[key]
    return {"index": collection.name, "documents": sorted(docs.values(), key=lambda d: str(d["document"]))}


@router.post("/index/reload")
def reload_index(who: str = Depends(admin)) -> dict[str, Any]:
    """Load the active index version now (a running server also notices on its own)."""
    started = rag_service.reload()
    return {"reload_started": started, "serving": rag_service.index_name}

"""
Index version lifecycle: build → eval → promote, rollback, gc (`legal-rag index …`).

The blue/green pattern: a new embedding model or chunking is built as a new version next
to the live one (serving is untouched), measured on the retrieval eval set, and switched
to only if it does not regress against the active version (the same quality gate the
evals use, evals/gate.py). The switch is one atomic registry write; the old version stays
on disk, so rollback is instant. The corpus folder is the source of truth: promote first
catches the new version up with any documents added while it was being built.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb

from legal_rag.ingest.pipeline import IngestReport, _ingest_locked
from legal_rag.ingest.readers import list_corpus_files
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.registry import IndexConfigError, IndexRegistry, index_fingerprint, version_name
from legal_rag.retrieval.store import resolve_index
from legal_rag.settings import Settings

logger = get_logger(__name__)

EVAL_DIR = "index_evals"  # inside VECTOR_DB_DIR: operational runs, not committed research results


def _corpus(config: Settings) -> list[str]:
    files = list_corpus_files(str(config.corpus_dir))
    if not files:
        raise IndexConfigError(f"No files in the corpus folder {config.corpus_dir}.")
    return files


def build(config: Settings, *, wait_s: float = 0.0) -> IngestReport:
    """Build (or resume building) the version the current settings describe. Never changes
    which version is active."""
    registry = IndexRegistry(config.vector_db_dir)
    fingerprint = index_fingerprint(config)
    name = version_name(config.chroma_collection_name, fingerprint)
    with registry.writer(wait_s):
        resolved = resolve_index(config)
        if resolved is not None and resolved[1] == fingerprint:
            raise IndexConfigError(
                f"The active index ({resolved[0]}) already has these settings; update it with `legal-rag ingest`."
            )
        return _ingest_locked(config, registry, name, fingerprint, _corpus(config), force=False)


def evaluate(config: Settings, name: str, dataset: str | None = None, subset: str | None = None) -> dict[str, Any]:
    """Run the retrieval eval on version ``name`` with the configured retriever and record the result
    in the registry. Dataset and subset default to INDEX_EVAL_DATASET / INDEX_EVAL_SUBSET."""
    dataset = dataset or config.index_eval_dataset
    subset = subset if subset is not None else config.index_eval_subset
    registry = IndexRegistry(config.vector_db_dir)
    registry.get(name)  # unknown version: fail before running anything
    out = Path(config.vector_db_dir) / EVAL_DIR / f"{name}-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    retriever = "scoped" if config.retriever == "scoped" else "hybrid"  # what serves questions is what is measured
    cmd = [sys.executable, "-m", "evals.run", "--mode", "retrieval", "--retriever", retriever, "--index", name,
           "--dataset", dataset, "--out", str(out), "--label", name]  # fmt: skip
    if subset:
        cmd += ["--subset", subset]
    # No shell, our own interpreter, and ``name`` is a registered version (checked above).
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise IndexConfigError(f"Eval of {name} failed (run it from the repository root):\n  " + "\n  ".join(tail))
    result = json.loads(out.read_text(encoding="utf-8"))
    record = {"path": str(out), "summary": result["summary"]["overall"], "dataset_sha256":
              result["meta"]["dataset_sha256"], "valid": result["meta"].get("valid", True)}  # fmt: skip
    with registry.writer(wait_s=30):
        registry.update(name, eval=record)
    return record


def _gate(registry: IndexRegistry, name: str, active: str, tolerance: float) -> list[str]:
    """Quality-gate failures of ``name`` against ``active`` (empty list = pass).

    Runs the evals' own gate (`python -m evals.gate RUN --baseline BASE`) in a subprocess, like
    `index eval`: the evals package lives in the repository, not in the installed app."""
    new, old = registry.get(name).get("eval"), registry.get(active).get("eval")
    if not new:
        raise IndexConfigError(f"{name} has no eval yet: run `legal-rag index eval {name}`.")
    if not old:
        raise IndexConfigError(f"The active index {active} has no eval to compare with: "
                               f"run `legal-rag index eval {active}`.")  # fmt: skip
    for record in (new, old):
        if not Path(record["path"]).exists():
            raise IndexConfigError(f"Eval result {record['path']} is missing: run the eval again.")
    cmd = [sys.executable, "-m", "evals.gate", new["path"], "--baseline", old["path"], "--tolerance", str(tolerance)]
    # No shell, our own interpreter; the paths are the eval files this module wrote.
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    out = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 0:
        return []
    if "QUALITY GATE FAILED" not in out:
        raise IndexConfigError(f"The quality gate could not run (run from the repository root): {out[-300:]}")
    return [line.strip() for line in out.splitlines() if line.startswith("  ")] or [out]


def promote(config: Settings, name: str, *, skip_eval_reason: str | None = None, wait_s: float = 0.0) -> str | None:
    """Make ``name`` the active version if it passes the quality gate against the current one
    (or with an explicit, recorded reason to skip it). Returns the version it replaced."""
    registry = IndexRegistry(config.vector_db_dir)
    with registry.writer(wait_s):
        version = registry.get(name)
        active = registry.active()
        if active == name:
            raise IndexConfigError(f"{name} is already the active index.")
        if version["status"] not in {"ready", "retired"}:
            raise IndexConfigError(f"{name} is {version['status']!r}; finish it with `legal-rag index build`.")
        if active and not skip_eval_reason:
            failures = _gate(registry, name, active, config.index_promote_tolerance)
            if failures:
                raise IndexConfigError(f"{name} regresses against {active}; not promoted:\n  " + "\n  ".join(failures))
        # Catch up with documents added or changed since the build (the corpus is the source of truth).
        _ingest_locked(config, registry, name, dict(version["fingerprint"]), _corpus(config), force=False)
        note = f"eval skipped: {skip_eval_reason}" if skip_eval_reason else (
            f"passed the quality gate against {active}" if active else "first index")  # fmt: skip
        return registry.activate(name, note=note)


def rollback(config: Settings, *, wait_s: float = 0.0) -> str:
    """Re-activate the most recent previous version that still exists. Returns its name."""
    registry = IndexRegistry(config.vector_db_dir)
    client = chromadb.PersistentClient(path=str(config.vector_db_dir))
    existing = {c.name for c in client.list_collections()}
    with registry.writer(wait_s):
        data = registry.load()
        active = data.get("active")
        for candidate in data.get("history", []):
            if candidate != active and candidate in data["versions"] and candidate in existing:
                registry.activate(candidate, note=f"rollback from {active}")
                return str(candidate)
    raise IndexConfigError("No previous index version to roll back to.")


def gc(config: Settings, keep: int | None = None, *, wait_s: float = 0.0) -> list[str]:
    """Delete versions beyond the ``keep`` most recent besides the active one. Returns them."""
    keep = config.index_keep_versions if keep is None else keep
    registry = IndexRegistry(config.vector_db_dir)
    client = chromadb.PersistentClient(path=str(config.vector_db_dir))
    removed: list[str] = []
    with registry.writer(wait_s):
        data = registry.load()
        active = data.get("active")

        # Most recently used first: activated last, or else built last.
        def last_used(n: str) -> float:
            v = data["versions"][n]
            return max(_ts(v.get("activated_at")), _ts(v.get("created_at")))

        others = sorted((n for n in data["versions"] if n != active), key=last_used, reverse=True)
        for name in others[keep:]:
            try:
                client.delete_collection(name)
            except (ValueError, chromadb.errors.NotFoundError):
                logger.info("Collection %s was already gone", name)
            registry.remove(name)
            removed.append(name)
    return removed


def _ts(iso: str | None) -> float:
    try:
        return datetime.fromisoformat(iso).timestamp() if iso else 0.0
    except ValueError:
        return 0.0


def describe(config: Settings) -> list[dict[str, Any]]:
    """Every version, active first, for `legal-rag index list`."""
    data = IndexRegistry(config.vector_db_dir).load()
    rows = []
    for name, v in data["versions"].items():
        fp = v.get("fingerprint", {})
        ev = v.get("eval") or {}
        rows.append({
            "name": name, "status": v.get("status"), "model": fp.get("embedding_model"),
            "chunking": f"{fp.get('chunking_strategy')}/{fp.get('chunk_size')}/{fp.get('chunk_overlap')}",
            "chunks": v.get("chunks"), "docs": v.get("docs"),
            "hit@5": (ev.get("summary") or {}).get("hit@5"), "created_at": v.get("created_at"),
        })  # fmt: skip
    rows.sort(key=lambda r: (r["status"] != "active", -_ts(r["created_at"])))
    return rows

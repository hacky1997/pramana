"""
Structured logging.

Modules keep using stdlib loggers (``get_logger(__name__)`` with %-style
messages). ``configure_logging`` routes all of them through structlog so every
line is one JSON object, and any context bound with ``bind_request(...)``
(request id, path, …) is attached automatically.

* server: JSON to stdout (containers/PaaS collect stdout)
* CLI chat: JSON to a file, so the conversation in the terminal stays readable
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import structlog

_configured = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def configure_logging(level: str = "INFO", fmt: str = "json", log_file: Path | None = None) -> None:
    """Idempotent. Call once at process start (CLI main / API lifespan)."""
    global _configured
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.stdlib.ExtraAdder(),
    ]
    renderer: Any = (
        structlog.processors.JSONRenderer() if fmt == "json" else structlog.dev.ConsoleRenderer(colors=False)
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
    )
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(log_file, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Quiet chatty libraries; keep their warnings.
    for noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers", "urllib3", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for uv in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(uv)
        lg.handlers.clear()
        lg.propagate = True
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


@contextmanager
def bind_request(**fields: Any) -> Iterator[None]:
    """Attach fields (e.g. request_id) to every log line emitted inside the block."""
    tokens = structlog.contextvars.bind_contextvars(**fields)
    try:
        yield
    finally:
        structlog.contextvars.reset_contextvars(**tokens)


def warn_removed_settings() -> None:
    """One warning per removed setting still set (settings.REMOVED_SETTINGS): it has no effect."""
    from legal_rag.settings import removed_settings_in_use

    for name, replacement in removed_settings_in_use().items():
        get_logger("legal_rag.settings").warning(
            "%s is no longer read and has no effect; use %s", name, replacement, extra={"setting": name}
        )

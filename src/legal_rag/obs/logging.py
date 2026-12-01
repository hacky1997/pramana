"""
Logging setup.

Loggers write to LOG_FILE (default ./server.log) so the interactive CLI stays
clean. Docker sets LOG_FILE to a mounted logs/ directory.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

_FORMAT = "[%(asctime)s] %(levelname)s %(name)s - %(message)s"


def _log_file() -> Path:
    # DECISION: read LOG_FILE straight from the environment - loggers are created
    # at import time, before Settings is constructed.
    return Path(os.getenv("LOG_FILE") or "server.log")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
        logger.propagate = False
        path = _log_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    return logger

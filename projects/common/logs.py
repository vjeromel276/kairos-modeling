"""Logging convention for projects: console (INFO) + timestamped file in logs/ (DEBUG)."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "logs"


def setup_logging(name: str) -> logging.Logger:
    """Return a logger writing to stdout and logs/<name>_YYYYMMDD_HHMMSS.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler, level in ((logging.StreamHandler(sys.stdout), logging.INFO),
                           (logging.FileHandler(log_file), logging.DEBUG)):
        handler.setLevel(level)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info(f"Log file: {log_file.relative_to(REPO_ROOT)}")
    return logger

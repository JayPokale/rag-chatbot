"""Lightweight structured logging + per-query audit trail (legal accountability)."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from .config import DATA_DIR

_AUDIT = DATA_DIR / "audit"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def audit(query: str, payload: dict[str, Any]) -> None:
    """Append-only retrieval/answer log. Every answer must be reconstructable."""
    try:
        _AUDIT.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "query": query, **payload}
        day = time.strftime("%Y-%m-%d")
        with (_AUDIT / f"{day}.jsonl").open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        get_logger("audit").warning("audit write failed", exc_info=False)

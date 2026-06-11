"""Lightweight structured logging + per-query audit trail (legal accountability)."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from .config import DATA_DIR

_AUDIT = DATA_DIR / "audit"
_TRACE_DIR = Path(__file__).resolve().parents[1] / "eval-out"

_trace_enabled: bool | None = None  # cached from settings


def _is_trace_enabled() -> bool:
    global _trace_enabled
    if _trace_enabled is None:
        try:
            from .config import get_settings
            _trace_enabled = bool(get_settings().p("trace", "enabled", default=False))
        except Exception:
            _trace_enabled = bool(os.getenv("TRACE_ENABLED", ""))
    return _trace_enabled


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


def trace(query_id: str, stage: str, **fields: Any) -> None:
    """Append a per-stage trace line to eval-out/trace-<date>.jsonl when enabled.

    Gated by trace.enabled in pipeline.yaml (or TRACE_ENABLED env). Zero overhead
    when disabled. Errors are swallowed — a trace failure must never break a query.
    """
    if not _is_trace_enabled():
        return
    try:
        _TRACE_DIR.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "query_id": query_id, "stage": stage, **fields}
        day = time.strftime("%Y-%m-%d")
        with (_TRACE_DIR / f"trace-{day}.jsonl").open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass

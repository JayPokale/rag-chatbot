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
_QLOG = DATA_DIR / "query_log"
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


def _qlog_enabled() -> bool:
    env = os.getenv("GST_QUERY_LOG")
    if env is not None:
        return env.strip().lower() not in ("0", "off", "false", "no")
    try:
        from .config import get_settings
        return bool(get_settings().p("logging", "query_log", default=True))
    except Exception:
        return True


def log_answer(question: str, answer: Any, latency_ms: float | None = None,
               extra: dict[str, Any] | None = None) -> None:
    """Append a RICH, human-reviewable record of one answered query to
    data/query_log/<date>.jsonl — question, full answer text, route, confidence,
    abstained, and every cited document (label + section/notification + source URL).

    This is the log the owner reviews to judge/iterate on answer quality (distinct from
    the terse `audit` trail). On by default; disable with GST_QUERY_LOG=off or
    logging.query_log: false. Never raises — logging must not break a query.
    """
    if not _qlog_enabled():
        return
    try:
        cites = []
        for c in getattr(answer, "citations", None) or []:
            cites.append({
                "label": getattr(c, "label", None),
                "doc_type": getattr(c, "doc_type", None),
                "section": getattr(c, "section_number", None),
                "notification": getattr(c, "notification_number", None),
                "effective_date": getattr(c, "effective_date", None),
                "source_url": getattr(c, "source_url", None),
            })
        # unique cited documents (what the answer actually leaned on)
        docs = sorted({(c["label"] or c["source_url"] or "").strip()
                       for c in cites if (c["label"] or c["source_url"])})
        record = {
            "ts": time.time(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "question": question,
            "route": getattr(answer, "route", None),
            "confidence": getattr(answer, "confidence", None),
            "abstained": getattr(answer, "abstained", None),
            "as_of": getattr(answer, "as_of", None),
            "answer": getattr(answer, "text", None),
            "n_citations": len(cites),
            "citations": cites,
            "cited_documents": docs,
            "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
        }
        if extra:
            record.update(extra)
        _QLOG.mkdir(parents=True, exist_ok=True)
        day = time.strftime("%Y-%m-%d")
        with (_QLOG / f"{day}.jsonl").open("a") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
    except Exception:
        get_logger("qlog").warning("query-log write failed", exc_info=False)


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

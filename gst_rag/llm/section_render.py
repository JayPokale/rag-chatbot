"""LLM-clean a cited section for display.

Given the raw extracted chunk (often OCR-garbled, broken spacing), produce a
concise title + readable body. Lazy + disk-cached: rendering all ~3540 chunks at
ingest would blow the free-tier rate limit, so we render only the section a user
actually opens, then cache it by content hash. Graceful: on stub / 429 / parse
failure we pass the raw text straight through (never block the panel).
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from ..config import DATA_DIR
from ..logging_utils import get_logger
from .client import get_llm

log = get_logger("section_render")

_CACHE = DATA_DIR / ".section_cache.json"

_SYS = (
    "You clean ONE GST legal provision for on-screen display. You are given raw "
    "extracted text that may contain OCR noise, broken spacing, or stray symbols. "
    'Return STRICT JSON: {"title": "...", "text": "..."}.\n'
    "- title: a short heading (<= 70 chars) naming the provision (e.g. "
    "'Section 16(2) — Conditions for claiming ITC').\n"
    "- text: the SAME provision rewritten clean and readable. Fix spacing/OCR "
    "errors and paragraphing only. Keep every legal detail, number, clause letter, "
    "proviso and citation verbatim. Do NOT summarise, add, interpret, or omit "
    "substance. No markdown, no commentary."
)


# In-process memo of the parsed cache, invalidated by file mtime. cached_title()
# runs per-citation on every query, so re-reading + json-parsing the file each
# call (esp. as it grows) added avoidable per-query latency.
_MEMO: dict = {}
_MEMO_MTIME: float = -1.0


def _load() -> dict:
    global _MEMO, _MEMO_MTIME
    try:
        mtime = _CACHE.stat().st_mtime
    except OSError:
        return {}
    if mtime != _MEMO_MTIME:
        try:
            _MEMO = json.loads(_CACHE.read_text())
        except Exception:
            _MEMO = {}
        _MEMO_MTIME = mtime
    return _MEMO


def _save(d: dict) -> None:
    global _MEMO, _MEMO_MTIME
    try:
        _CACHE.write_text(json.dumps(d))
        _MEMO = d
        _MEMO_MTIME = _CACHE.stat().st_mtime
    except Exception as e:  # pragma: no cover
        log.warning("section cache save failed: %s", e)


def _parse(out: str) -> dict | None:
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    text = str(d.get("text", "")).strip()
    if not text:
        return None
    return {"title": str(d.get("title", "")).strip(), "text": text}


def cached_title(raw: str, hint: str = "") -> str | None:
    """Clean LLM title if this section was already rendered (no LLM call). Lets a
    citation label upgrade to the nice title once the user has opened it."""
    raw = (raw or "").strip()
    if not raw:
        return None
    key = hashlib.sha256(f"{hint}\x00{raw}".encode()).hexdigest()
    entry = _load().get(key)
    title = (entry or {}).get("title") if entry else None
    return title or None


def render_section(raw: str, hint: str = "") -> dict:
    """Return {title, text, generated}. `generated` False => raw passthrough."""
    raw = (raw or "").strip()
    if not raw:
        return {"title": hint, "text": "", "generated": False}
    # Env kill-switch (e.g. offline/quota): SECTION_RENDER=0 -> always passthrough.
    if os.getenv("SECTION_RENDER", "1") not in ("1", "true", "True"):
        return {"title": hint, "text": raw, "generated": False}

    key = hashlib.sha256(f"{hint}\x00{raw}".encode()).hexdigest()
    cache = _load()
    if key in cache:
        return {**cache[key], "generated": True}

    llm = get_llm()
    if not llm.is_real:
        return {"title": hint, "text": raw, "generated": False}

    prompt = f"Provision reference: {hint or 'n/a'}\n\nRaw text:\n{raw}"
    try:
        out = llm.complete(prompt, system=_SYS, temperature=0.0, max_tokens=1200)
        data = _parse(out)
    except Exception as e:  # pragma: no cover
        log.warning("section render failed: %s", e)
        data = None
    if not data:
        return {"title": hint, "text": raw, "generated": False}

    cache[key] = data
    _save(cache)
    return {**data, "generated": True}

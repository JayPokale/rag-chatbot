"""Contextual retrieval (Anthropic method) — each chunk self-describes its place.

A bare clause like "(b) such tax has been paid to the Government" is nearly
unsearchable in isolation: it never names its section or its subject. Anthropic's
contextual-retrieval trick prepends one LLM-written sentence situating the chunk in
its document ("This is condition (b) of Section 16(2) of the CGST Act on input tax
credit eligibility, requiring the supplier to have remitted the tax."). That single
line lifts the chunk's dense + lexical recall sharply.

Cost: one LLM call per chunk at ingest. Production hardening (2026-07-03 — the first
attempt died at chunk 18/2127 on a free-tier 429 and left a half-annotated index):
  - OFF by default (CONTEXTUAL_RETRIEVAL=true / chunking.contextual_retrieval to enable)
  - the model sees the chunk's BREADCRUMB (Act > Chapter > Section) + the doc head, so
    the context line names the right provision instead of guessing from page 1
  - PARALLEL annotation (CONTEXTUAL_WORKERS, default 6) — the calls are independent
  - per-chunk retry (2 attempts) instead of aborting the whole document on one failure
  - disk cache by chunk content hash, flushed every 50 new entries (a crash keeps
    progress; re-runs and resumed ingests are free)
  - STRICT failure gate (CONTEXTUAL_STRICT, default true): if >20% of the live calls
    for a document fail after >=20 attempts, raise — the per-doc isolation in
    scripts/ingest.py records the doc as FAILED instead of silently indexing it
    half-annotated. Set CONTEXTUAL_STRICT=false to degrade to best-effort.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Optional

from ..config import ROOT
from ..logging_utils import get_logger
from ..schema import Chunk, content_hash

log = get_logger("contextual")

_CACHE_PATH = ROOT / "data" / ".context_cache.json"
_CACHE_LOCK = threading.Lock()
_FLUSH_EVERY = 50

_PROMPT = (
    "<document>\n{doc}\n</document>\n\n"
    "This chunk sits at: {crumb}\n"
    "<chunk>\n{chunk}\n</chunk>\n\n"
    "Write ONE sentence (max 30 words) situating this chunk for legal search "
    "retrieval: name the Act, the section/rule number, and the legal subject it "
    "governs, using the terms a taxpayer would search for. "
    "Answer with the sentence only, no preamble."
)


def enabled() -> bool:
    env = os.getenv("CONTEXTUAL_RETRIEVAL")
    if env is not None:
        return env.lower() == "true"
    from ..config import get_settings
    return bool(get_settings().p("chunking", "contextual_retrieval", default=False))


def _strict() -> bool:
    return os.getenv("CONTEXTUAL_STRICT", "true").lower() != "false"


def _workers() -> int:
    try:
        return max(1, int(os.getenv("CONTEXTUAL_WORKERS", "6")))
    except ValueError:
        return 6


def _load_cache() -> dict[str, str]:
    try:
        return json.loads(_CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache))
        os.replace(tmp, _CACHE_PATH)
    except Exception as e:  # pragma: no cover
        log.warning("context cache save failed: %s", e)


def _context_for(llm, doc_head: str, ch: Chunk) -> Optional[str]:
    """One chunk's context line from the LLM, with a small retry. None on failure."""
    crumb = ch.parent_section_path or "(no breadcrumb)"
    prompt = _PROMPT.format(doc=doc_head, crumb=crumb, chunk=ch.text[:1200])
    for attempt in (1, 2):
        try:
            out = llm.complete(prompt, model="small", temperature=0.0, max_tokens=70).strip()
            if out and not out.startswith("[STUB"):
                # one line only; a rambling multi-line reply keeps its first sentence
                return out.splitlines()[0].strip()
        except Exception as e:
            log.debug("contextual call failed (attempt %d): %s", attempt, e)
    return None


def contextualize(chunks: list[Chunk], doc_head: str) -> int:
    """Prepend an LLM context line to each chunk.text in place. Returns #annotated.

    `doc_head` is a short stand-in for the whole document (title + opening); the
    chunk's own breadcrumb carries the precise location (Act > Chapter > Section).
    """
    if not enabled() or not chunks:
        return 0
    from ..llm.client import get_llm

    llm = get_llm()
    if not llm.is_real:
        if _strict():
            raise RuntimeError(
                "contextual retrieval is ON but no live LLM is configured — refusing "
                "to build a context-less index silently (CONTEXTUAL_STRICT=false to "
                "degrade to plain chunks)")
        log.warning("contextual retrieval on but no live LLM; skipping")
        return 0

    cache = _load_cache()
    # Doc-head budget: Anthropic's canonical prompt shows the model the WHOLE document;
    # we cap it, but generously — the doc head is the SHARED PREFIX of every chunk call
    # for that document, so vLLM's automatic prefix caching computes its KV once and
    # every subsequent chunk call reuses it (order the prompt doc-first for this).
    # 4000 chars ≈ 1k tokens: much better situating for long circulars at near-zero
    # marginal prefill. Tune with CONTEXTUAL_DOC_HEAD.
    try:
        head_cap = max(500, int(os.getenv("CONTEXTUAL_DOC_HEAD", "4000")))
    except ValueError:
        head_cap = 4000
    doc_head = (doc_head or "")[:head_cap]
    new_entries = 0
    attempts = 0
    failures = 0
    lock = threading.Lock()

    todo = [ch for ch in chunks if content_hash(ch.text) not in cache]
    hit = len(chunks) - len(todo)
    if todo:
        from concurrent.futures import ThreadPoolExecutor

        def _work(ch: Chunk):
            nonlocal new_entries, attempts, failures
            key = content_hash(ch.text)
            ctx = _context_for(llm, doc_head, ch)
            with lock:
                attempts += 1
                if ctx:
                    cache[key] = ctx
                    new_entries += 1
                    if new_entries % _FLUSH_EVERY == 0:
                        with _CACHE_LOCK:
                            _save_cache(cache)
                else:
                    failures += 1

        with ThreadPoolExecutor(max_workers=_workers()) as pool:
            list(pool.map(_work, todo))

    # apply from cache (covers both fresh annotations and prior-run hits)
    annotated = 0
    for ch in chunks:
        ctx = cache.get(content_hash(ch.text))
        if ctx:
            ch.text = f"{ctx}\n{ch.text}"
            annotated += 1

    if new_entries:
        with _CACHE_LOCK:
            _save_cache(cache)

    log.info("contextual: %d/%d annotated (cache hits %d, new %d, failed %d)",
             annotated, len(chunks), hit, new_entries, failures)
    if _strict() and attempts >= 20 and failures / attempts > 0.20:
        raise RuntimeError(
            f"contextual retrieval failing hard: {failures}/{attempts} live calls "
            f"failed — LLM down or throttled. Doc marked failed rather than indexed "
            f"half-annotated (CONTEXTUAL_STRICT=false to accept partial coverage).")
    return annotated

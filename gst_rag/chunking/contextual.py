"""Contextual retrieval (Anthropic method) — each chunk self-describes its place.

A bare clause like "(b) such tax has been paid to the Government" is nearly
unsearchable in isolation: it never names its section or its subject. Anthropic's
contextual-retrieval trick prepends one LLM-written sentence situating the chunk in
its document ("This is condition (b) of Section 16(2) of the CGST Act on input tax
credit eligibility, requiring the supplier to have remitted the tax."). That single
line lifts the chunk's dense + lexical recall sharply.

Cost: one LLM call per chunk at ingest. To keep this viable on free APIs:
  - OFF by default (CONTEXTUAL_RETRIEVAL=true to enable),
  - uses the small free model,
  - cached by chunk content hash on disk, so re-ingests and 429 retries are free
    and a rate-limit mid-run only loses the un-cached remainder.

If the LLM is unavailable or errors, contextualisation is skipped (the breadcrumb
the splitter already injects remains), never injecting a degraded line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from ..config import ROOT
from ..logging_utils import get_logger
from ..schema import Chunk, content_hash

log = get_logger("contextual")

_CACHE_PATH = ROOT / "data" / ".context_cache.json"
_PROMPT = (
    "<document>\n{doc}\n</document>\n\n"
    "Here is a chunk from that document:\n<chunk>\n{chunk}\n</chunk>\n\n"
    "Give a short, single-sentence context (max 25 words) situating this chunk "
    "within the document for search retrieval: name the Act/section/topic it "
    "belongs to and its subject. Answer with the sentence only, no preamble."
)


def enabled() -> bool:
    env = os.getenv("CONTEXTUAL_RETRIEVAL")
    if env is not None:
        return env.lower() == "true"
    from ..config import get_settings
    return bool(get_settings().p("chunking", "contextual_retrieval", default=False))


def _load_cache() -> dict[str, str]:
    try:
        return json.loads(_CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(cache))
    except Exception as e:  # pragma: no cover
        log.warning("context cache save failed: %s", e)


def contextualize(chunks: list[Chunk], doc_head: str) -> int:
    """Prepend an LLM context line to each chunk.text in place. Returns #annotated.

    `doc_head` is a short stand-in for the whole document (title + opening) so the
    model can place the chunk without us shipping the entire statute per call.
    """
    if not enabled() or not chunks:
        return 0
    from ..llm.client import get_llm

    llm = get_llm()
    if not llm.is_real:
        log.warning("contextual retrieval on but no live LLM; skipping")
        return 0

    cache = _load_cache()
    doc_head = (doc_head or "")[:1500]
    annotated = 0
    dirty = False
    for ch in chunks:
        key = content_hash(ch.text)
        ctx: Optional[str] = cache.get(key)
        if ctx is None:
            try:
                ctx = llm.complete(
                    _PROMPT.format(doc=doc_head, chunk=ch.text[:1200]),
                    model="small",
                    temperature=0.0,
                    max_tokens=60,
                ).strip()
                if ctx.startswith("[STUB"):     # LLM fell through to stub -> stop
                    log.warning("contextual: LLM returned stub, stopping (rate limit?)")
                    break
                cache[key] = ctx
                dirty = True
            except Exception as e:  # pragma: no cover
                log.warning("contextual call failed: %s", e)
                break
        if ctx:
            ch.text = f"{ctx}\n{ch.text}"
            annotated += 1
    if dirty:
        _save_cache(cache)
    log.info("contextual retrieval annotated %d/%d chunks", annotated, len(chunks))
    return annotated

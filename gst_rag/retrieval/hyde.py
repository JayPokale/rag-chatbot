"""HyDE — Hypothetical Document Embeddings (Gao et al. 2023).

A paraphrased question ("ITC on motor vehicles") embeds far from the statute chunk
that answers it ("input tax credit shall not be available in respect of motor
vehicles"), so dense retrieval misses it. HyDE first asks the LLM for a short
hypothetical answer in statutory language, then embeds THAT for the dense search — it
lands much closer to the real provision. The sparse (lexical) side keeps the raw
query so exact section / notification numbers stay literal (HyDE could invent them).

LLM-gated: one small-model call per query. Falls back to the raw query whenever the
LLM is offline / throttled / stubbed, so it never breaks retrieval — it only helps
when the LLM is available. Cheap once the 70B is self-hosted; on free tiers throttle
it off with HYDE_ENABLED=false.

DISK CACHE: a generated passage is persisted to data/.hyde_cache.json (override with
HYDE_CACHE_PATH). The eval harness measured HyDE moving real queries (ITC §16,
invoice §31, demand §73) from rerank-MISS to top-2 — but on the free tier HyDE
returns nothing while throttled, so recall silently degraded. Persisting passages
makes a once-seen query throttle-immune: the disk hit serves it with no LLM call.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..config import DATA_DIR, get_settings
from ..logging_utils import get_logger

log = get_logger("hyde")

_PROMPT = (
    "Write a short hypothetical answer (2-3 sentences) to the GST question below, as "
    "if quoting the CGST Act / Rules. Use precise statutory wording and the terms the "
    "law itself uses (e.g. 'blocked credit', 'shall not be entitled', 'ineligible', "
    "section / rule names). State the rule plainly; do NOT add citations, caveats, "
    "disclaimers, or say you are unsure.\n\nQUESTION: {q}\n\nPASSAGE:"
)

# in-process memo (incl. None results, so a throttled query isn't retried mid-run)
# + a lazily-loaded disk layer that persists ONLY successful passages across runs.
_MEM: dict[str, str | None] = {}
_DISK: dict[str, str] = {}
_DISK_LOADED = False


def enabled() -> bool:
    env = os.getenv("HYDE_ENABLED")
    if env is not None:
        return env.lower() == "true"
    return bool(get_settings().p("retrieval", "hyde", default=True))


def _variants() -> int:
    """How many hypothetical passages to generate (multi-HyDE). 1 = classic HyDE
    (one cached call). >1 adds temperature-sampled variants for recall on hard
    paraphrases — N extra LLM calls/query, so default 1 (throttle-friendly)."""
    try:
        return max(1, int(get_settings().p("retrieval", "hyde_variants", default=1)))
    except Exception:
        return 1


def augment_query(query: str) -> str:
    """`query + hypothetical passage(s)` for BOTH retrieval and rerank, or the raw
    query when HyDE is off / the LLM is down. With hyde_variants=1 this is one cached
    LLM call per query; >1 appends diverse variants (multi-HyDE). The raw query stays
    inline so its terms still count and the cross-encoder also sees statutory wording."""
    if not enabled():
        return query
    n = _variants()
    if n <= 1:
        passage = hyde_passage(query)
        return f"{query}\n{passage}" if passage else query
    passages = hyde_passages(query, n)
    return query + "\n" + "\n".join(passages) if passages else query


def hyde_passages(query: str, n: int) -> list[str]:
    """Up to `n` hypothetical passages: variant 0 is the deterministic cached one;
    1..n-1 are temperature-sampled, separately cached. Skips any that fail/stub."""
    out: list[str] = []
    p0 = hyde_passage(query)
    if p0:
        out.append(p0)
    for v in range(1, n):
        p = _variant_passage(f"{query}\x01v{v}", query)
        if p:
            out.append(p)
    return out


def _variant_passage(cache_key: str, query: str) -> str | None:
    if cache_key in _MEM:
        return _MEM[cache_key]
    _disk_load()
    if cache_key in _DISK:
        _MEM[cache_key] = _DISK[cache_key]
        return _DISK[cache_key]
    passage = _generate(query, temperature=0.7)
    _MEM[cache_key] = passage
    if passage:
        _disk_put(cache_key, passage)
    return passage


def _cache_path() -> Path:
    return Path(os.getenv("HYDE_CACHE_PATH") or (DATA_DIR / ".hyde_cache.json"))


def _disk_load() -> None:
    global _DISK_LOADED, _DISK
    if _DISK_LOADED:
        return
    p = _cache_path()
    try:
        _DISK = json.loads(p.read_text()) if p.exists() else {}
    except Exception as e:  # corrupt / unreadable -> start empty, don't crash retrieval
        log.warning("hyde disk cache read failed (%s); ignoring", e)
        _DISK = {}
    _DISK_LOADED = True


def _disk_put(query: str, passage: str) -> None:
    _disk_load()
    _DISK[query] = passage
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_DISK, ensure_ascii=False, indent=0))
    except Exception as e:
        log.warning("hyde disk cache write failed: %s", e)


def hyde_passage(query: str) -> str | None:
    """Hypothetical statutory passage for `query`, or None to fall back to the raw
    query (LLM offline / throttled / empty). Served from the in-process memo, then the
    disk cache (throttle-immune for a once-seen query), else generated and persisted."""
    if query in _MEM:
        return _MEM[query]
    _disk_load()
    if query in _DISK:
        _MEM[query] = _DISK[query]
        return _DISK[query]
    passage = _generate(query)
    _MEM[query] = passage
    if passage:
        _disk_put(query, passage)
    return passage


def _generate(query: str, temperature: float = 0.0) -> str | None:
    from ..llm.client import get_llm

    llm = get_llm()
    if not llm.is_real:
        return None
    # Default to the PRIMARY (70B) model: a weak 8B writes statute-flavoured but
    # WRONG hypotheticals (e.g. attributes motor vehicles to Rule 42, not §17(5)),
    # which drags dense retrieval toward the hallucination. Cheap once 70B is local.
    model = get_settings().p("retrieval", "hyde_model", default="primary")
    try:
        txt = llm.complete(_PROMPT.format(q=query), model=model,
                           temperature=temperature, max_tokens=128).strip()
    except Exception as e:
        log.warning("hyde generation failed: %s", e)
        return None
    if not txt or txt.lstrip().startswith("[STUB"):
        return None
    return txt


def _cache_clear() -> None:
    """Drop the in-process memo + force a disk reload (used by tests)."""
    global _DISK_LOADED
    _MEM.clear()
    _DISK.clear()
    _DISK_LOADED = False


# back-compat shim: callers/tests use hyde_passage.cache_clear() (was an lru_cache).
hyde_passage.cache_clear = _cache_clear  # type: ignore[attr-defined]

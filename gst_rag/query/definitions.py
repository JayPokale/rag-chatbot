"""Definition (§2) term linking for query-time context augmentation (6.B).

Ingest-time: extract_definitions(chunks) writes data/definitions.json.
Query-time: match_definitions(query) returns chunk_ids for matched §2 terms.

Missing definitions.json → no-op (feature simply off).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..schema import Chunk

from ..config import DATA_DIR, get_settings
from ..logging_utils import get_logger

log = get_logger("definitions")

_DEFS_PATH = DATA_DIR / "definitions.json"


@lru_cache(maxsize=1)
def _load_defs() -> dict[str, list[str]]:
    """Load definitions.json → {term_lower: [chunk_id, ...]}. Cached per process."""
    if not _DEFS_PATH.exists():
        return {}
    try:
        return json.loads(_DEFS_PATH.read_text())
    except Exception as e:
        log.debug("definitions.json load failed: %s", e)
        return {}


def match_definitions(query: str) -> list[str]:
    """Longest-match scan of query against the definition dictionary.

    Returns a list of chunk_ids (up to definition_max from config) for §2 terms
    found in the query. Returns [] if definitions.json is absent or no match.
    """
    cfg = get_settings()
    if not cfg.p("retrieval", "definition_linking", default=True):
        return []
    defs = _load_defs()
    if not defs:
        return []

    q_lower = query.lower()
    max_defs = int(cfg.p("retrieval", "definition_max", default=2))

    # longest-match: try multi-word terms first
    matched_ids: list[str] = []
    matched_terms: set[str] = set()
    sorted_terms = sorted(defs.keys(), key=len, reverse=True)
    for term in sorted_terms:
        # avoid double-match of a sub-term already covered by a longer term
        if any(term in mt or mt in term for mt in matched_terms):
            continue
        if re.search(rf"\b{re.escape(term)}\b", q_lower):
            matched_terms.add(term)
            matched_ids.extend(defs[term])
            if len(matched_terms) >= max_defs:
                break

    # deduplicate while preserving order
    seen: set[str] = set()
    result: list[str] = []
    for cid in matched_ids:
        if cid not in seen:
            seen.add(cid)
            result.append(cid)
    return result[:max_defs]


# ---- ingest-time extraction ----

_CLAUSE_RE = re.compile(
    r'\(\d+[A-Za-z]?\)\s+[““”]?([a-z][a-z ,\-/]{2,40})[““”]?\s+means',
    re.I,
)


def extract_definitions(chunks: list["Chunk"]) -> dict[str, list[str]]:
    """Extract §2 definition terms from chunks at ingest time.

    Scans chunks with parent_section_path containing 'Section 2' for patterns
    like '(52) "goods" means'. Returns {term_lower: [chunk_id, ...]}.
    """
    defs: dict[str, list[str]] = {}
    for ch in chunks:
        path = ch.parent_section_path or ""
        if not re.search(r"\bSection\s+2\b", path, re.I):
            continue
        text = ch.text or ""
        for m in _CLAUSE_RE.finditer(text):
            term = m.group(1).strip().lower()
            if len(term) < 3:
                continue
            if term not in defs:
                defs[term] = []
            if ch.chunk_id not in defs[term]:
                defs[term].append(ch.chunk_id)
    return defs


def persist_definitions(defs: dict[str, list[str]]) -> None:
    """Write definitions to data/definitions.json and clear the lru_cache."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _DEFS_PATH.write_text(json.dumps(defs, indent=2, ensure_ascii=False))
        _load_defs.cache_clear()
        log.info("definitions.json written: %d terms", len(defs))
    except Exception as e:
        log.warning("definitions.json write failed: %s", e)

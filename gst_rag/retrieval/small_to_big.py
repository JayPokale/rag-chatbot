"""Small-to-big: search precise small chunks, feed the LLM the parent provision.

Precision of sub-clause matching + context of the whole section. Surrounding
clauses often change a provision's meaning, so we expand before generation.
"""
from __future__ import annotations

from ..config import get_settings
from ..schema import RetrievalHit


def expand_to_parents(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    if not get_settings().p("retrieval", "small_to_big", default=True):
        return hits
    seen_parents: set[str] = set()
    out: list[RetrievalHit] = []
    for h in hits:
        ch = h.chunk
        if ch.parent_text:
            key = f"{ch.doc_id}:{ch.parent_section_path}"
            if key in seen_parents:
                continue  # dedupe: one parent section even if 2 sub-clauses matched
            seen_parents.add(key)
        out.append(h)
    return out

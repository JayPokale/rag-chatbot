"""Small-to-big: search precise small chunks, feed the LLM the parent provision.

Precision of sub-clause matching + context of the whole section. Surrounding
clauses often change a provision's meaning, so we expand before generation.
"""
from __future__ import annotations

from ..config import get_settings
from ..schema import RetrievalHit

# Must track llm.prompts.build_context's max_block_chars: the dedup below is only
# valid when generation will actually SEE the whole parent in one block.
_PARENT_FITS_CHARS = 1800


def expand_to_parents(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Dedupe sibling sub-clause hits to one per parent — but ONLY when the parent
    text actually fits a generation context block. build_context truncates an
    oversized parent back to the matched CHUNK text, so for a long section (§17,
    §50, §73…) sibling hits are NOT redundant: collapsing them dropped §73(2)/(10)
    from the context whenever §73(8) ranked first, and the answer said "the
    excerpts don't contain the time limits" (Q16, 2026-07-06)."""
    if not get_settings().p("retrieval", "small_to_big", default=True):
        return hits
    seen_parents: set[str] = set()
    out: list[RetrievalHit] = []
    for h in hits:
        ch = h.chunk
        if ch.parent_text and len(ch.parent_text) <= _PARENT_FITS_CHARS:
            key = f"{ch.doc_id}:{ch.parent_section_path}"
            if key in seen_parents:
                continue  # dedupe: one parent section even if 2 sub-clauses matched
            seen_parents.add(key)
        out.append(h)
    return out

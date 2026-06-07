"""Chunk dedup.

GST docs repeat text two different ways:
  - WITHIN a document: page headers, repeated form labels, the standard closing
    boilerplate ("Difficulties, if any, may be brought to the notice of the Board.").
  - ACROSS documents: the Bare Law carries every section verbatim, and instructions
    / guidelines quote those same provisions.

Intra-doc repeats are pure noise — always safe to drop. Cross-doc repeats are NOT:
dropping the bare-law Rule 86A because a Guidelines circular quotes it collapses
citation diversity (the user then sees five hits from one doc instead of the statute
*and* the circulars that interpret it). So cross-doc dedup is OFF by default, gated
behind `dedup.cross_doc`.

When cross_doc IS enabled, ingestion is authority-ordered (statutes before
instructions, see crawler.walk_local) so the surviving copy is the most
authoritative source of that text.
"""
from __future__ import annotations

from functools import lru_cache

from ..logging_utils import get_logger
from ..schema import Chunk

log = get_logger("dedup")


class Deduper:
    """Drops chunks whose normalized text was already seen.

    cross_doc=False (default): the dedup key is (doc_id, hash), so only repeats
        within the SAME document are dropped; identical text in a different document
        is kept, preserving citation diversity.
    cross_doc=True: the key is the bare hash, so a passage is kept once across the
        whole corpus (authority-first ingest order keeps the most authoritative copy).
    """

    def __init__(self, seen=None, cross_doc: bool = False) -> None:
        self.cross_doc = cross_doc
        self.seen: set = set(seen or ())
        self.kept = 0
        self.dropped = 0

    def _key(self, ch: Chunk):
        return ch.content_hash if self.cross_doc else (ch.doc_id, ch.content_hash)

    def filter_new(self, chunks: list[Chunk]) -> list[Chunk]:
        out: list[Chunk] = []
        for ch in chunks:
            if not ch.content_hash:
                out.append(ch)
                self.kept += 1
                continue
            key = self._key(ch)
            if key in self.seen:
                self.dropped += 1
                continue
            self.seen.add(key)
            out.append(ch)
            self.kept += 1
        return out


@lru_cache(maxsize=1)
def get_deduper() -> Deduper:
    """Process-wide deduper. With cross_doc enabled it is seeded from whatever the
    store already holds so incremental ingests dedup against existing data too (a
    fresh store seeds empty). Per-doc mode needs no seed: re-ingesting a document
    overwrites its own points (deterministic uuid5 ids)."""
    from ..config import get_settings

    cross_doc = bool(get_settings().p("dedup", "cross_doc", default=False))
    seen: set = set()
    if cross_doc:
        try:
            from ..vectorstore import get_store

            seen = get_store().seen_hashes()
            if seen:
                log.info("dedup seeded with %d existing content hashes", len(seen))
        except Exception as e:  # never block ingestion on seeding
            log.warning("dedup seed skipped: %s", e)
    return Deduper(seen, cross_doc=cross_doc)

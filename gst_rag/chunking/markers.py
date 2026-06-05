"""Shared sentinels for layout-aware chunking.

Lives in a dependency-free module so both the ingestion layout parser and the
chunking splitter can import it without creating an ingestion<->chunking cycle.

A detected visual heading is emitted as a line:  \x1fHEADING\x1f<level>\x1f<text>
`\x1f` (ASCII Unit Separator) never occurs in real document text, so the marker
round-trips safely and is stripped before chunk text is emitted.
"""
from __future__ import annotations

HSEP = "\x1f"
HEAD_PREFIX = f"{HSEP}HEADING{HSEP}"

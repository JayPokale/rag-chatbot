"""Source crawler stub. Production: scheduled Scrapy/Playwright pollers per source
(CBIC, gst.gov.in, court sites) with portal-diff / RSS detection.

Here: a manifest-driven fetcher + local-dir walker so the pipeline is runnable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ..config import DATA_DIR
from ..logging_utils import get_logger

log = get_logger("crawler")

# Real source registry (poll targets). Wire to Scrapy spiders in production.
SOURCES = {
    "cbic_acts": "https://cbic-gst.gov.in/CGST-bill-e.html",
    "cbic_rules": "https://cbic-gst.gov.in/cgst-rules.html",
    "cbic_notifications": "https://cbic-gst.gov.in/central-tax-notfn.html",
    "cbic_circulars": "https://cbic-gst.gov.in/cgst-circulars.html",
}


def _ingest_rank(p: Path) -> int:
    """Authority order for ingestion. Statutes (the Bare Law / Acts & Rules) carry
    the canonical text of every provision, so ingest them FIRST: cross-doc dedup is
    first-wins, so the authoritative copy of a section is the one that survives and
    instructions/circulars that merely quote it get deduped to it."""
    n = p.name.lower()
    if any(k in n for k in ("bare-law", "bare law", "acts-and-rules", "acts_and_rules")):
        return 0
    return 1


def walk_local(folder: Path | None = None) -> Iterator[Path]:
    """Yield ingestable files from data/raw (drop-folder ingestion), authority-first."""
    folder = folder or (DATA_DIR / "raw")
    if not folder.exists():
        log.warning("no raw folder at %s", folder)
        return
    for p in sorted(folder.rglob("*"), key=lambda x: (_ingest_rank(x), x.name)):
        # case-law corpus lives in its OWN reference index (scripts/reingest_cases.sh,
        # QDRANT_PATH_REF) — 17k case .md files must never leak into the statute index.
        if "cases_md" in p.parts:
            continue
        if p.suffix.lower() in (".pdf", ".html", ".htm", ".txt", ".md"):
            yield p


def fetch(url: str, dest: Path) -> Path | None:  # pragma: no cover - network
    """Download one source doc. Stubbed-safe: returns None on failure."""
    try:
        import httpx

        r = httpx.get(url, timeout=30, follow_redirects=True)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return dest
    except Exception as e:
        log.error("fetch failed %s: %s", url, e)
        return None

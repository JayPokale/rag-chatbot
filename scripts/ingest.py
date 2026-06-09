"""Ingest all docs from data/raw (or a given path). Loads rate seed too."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from gst_rag.config import DATA_DIR
from gst_rag.ingestion import ingest_path
from gst_rag.ingestion.crawler import walk_local
from gst_rag.logging_utils import get_logger
from gst_rag.rates.db import get_rates_db
from gst_rag.schema import RateRow

log = get_logger("ingest_script")


def load_rates() -> None:
    seed = DATA_DIR / "rates_seed.json"
    if seed.exists():
        rows = [RateRow(**r) for r in json.loads(seed.read_text())]
        get_rates_db().upsert(rows)
        log.info("loaded %d rate rows", len(rows))


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    total = 0
    if target and target.is_file():
        total += ingest_path(target)
    else:
        for p in walk_local(target):
            total += ingest_path(p)
    load_rates()
    # Flush the semantic cache so a changed corpus can't serve stale answers. With
    # Redis (shared) this clears the cache the API reads too; with the in-memory cache
    # it only clears THIS process — restart the API (or use Redis) to drop its cache.
    try:
        from gst_rag.cache import get_cache

        dropped = get_cache().invalidate_all()
        log.info("cache flush: %d entries dropped", dropped)
    except Exception as e:
        log.warning("cache flush skipped: %s", e)
    # Flush embedded (file-mode) Qdrant to disk before exit, else the data is lost.
    from gst_rag.vectorstore import get_store

    get_store().close()
    log.info("DONE: %d chunks ingested", total)


if __name__ == "__main__":
    main()

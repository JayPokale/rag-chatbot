"""Initialize Qdrant collection (named dense+sparse vectors) and Postgres rates.
Safe to re-run — create-if-missing by default. Use --force or GST_INIT_FORCE=1
for an intentional wipe + recreate (data-destructive, use with care)."""
from __future__ import annotations

import argparse
import os

from gst_rag.config import get_settings
from gst_rag.logging_utils import get_logger

log = get_logger("init_db")


def init_qdrant(force: bool = False) -> None:
    s = get_settings()
    try:
        from qdrant_client import QdrantClient

        from gst_rag.vectorstore.qdrant_store import ensure_collection

        c = QdrantClient(url=s.qdrant_url, timeout=5)
        dim = s.models.get("embedding", {}).get("dim", 1024)
        quant = s.p("retrieval", "quantization", default="int8")

        if not force and c.collection_exists(s.qdrant_collection):
            count = c.count(s.qdrant_collection).count
            log.info(
                "qdrant collection '%s' exists (%d points) — preserved; "
                "pass --force / GST_INIT_FORCE=1 to recreate",
                s.qdrant_collection, count,
            )
        else:
            ensure_collection(c, s.qdrant_collection, dim, recreate=force, quantization=quant)
            log.info("qdrant collection '%s' ready (dim=%d, quant=%s, force=%s)",
                     s.qdrant_collection, dim, quant, force)
    except Exception as e:
        log.warning("qdrant init skipped: %s", e)


def init_postgres() -> None:
    from gst_rag.rates.db import get_rates_db

    db = get_rates_db()  # constructor runs DDL (bitemporal schema + indexes)
    log.info("postgres rates ready (%s)", "connected" if db.connected else "in-memory fallback")


def init_neo4j() -> None:
    from gst_rag.graph import get_graph

    g = get_graph()  # constructor runs _ensure_schema (Provision.key constraint)
    log.info("neo4j graph ready (%s)", "connected" if g.connected else "in-memory fallback")


def init_redis() -> None:
    from gst_rag.cache import get_cache

    c = get_cache()  # constructor runs _ensure_index (RediSearch HNSW if available)
    log.info("redis cache ready (%s, search=%s)", c.backend, c.search_backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialise data stores for GST RAG.")
    parser.add_argument(
        "--force", action="store_true",
        help="Recreate the Qdrant collection (DESTROYS existing indexed data).",
    )
    args = parser.parse_args()

    force = args.force or bool(os.getenv("GST_INIT_FORCE"))
    if force:
        log.warning("--force/GST_INIT_FORCE set: Qdrant collection will be RECREATED (data wiped)")

    init_qdrant(force=force)
    init_postgres()
    init_neo4j()
    init_redis()

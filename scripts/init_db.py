"""Initialize Qdrant collection (named dense+sparse vectors) and Postgres rates.
Safe to re-run. Skips backends that aren't up (logs + continues)."""
from __future__ import annotations

from gst_rag.config import get_settings
from gst_rag.logging_utils import get_logger

log = get_logger("init_db")


def init_qdrant() -> None:
    s = get_settings()
    try:
        from qdrant_client import QdrantClient, models as qm

        c = QdrantClient(url=s.qdrant_url, timeout=5)
        dim = s.models.get("embedding", {}).get("dim", 1024)
        c.recreate_collection(
            collection_name=s.qdrant_collection,
            vectors_config={"dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"sparse": qm.SparseVectorParams()},
        )
        # payload indexes: keyword for equality, datetime for the as_of range filter
        for field in ("meta.is_active", "meta.document_type", "content_hash"):
            try:
                c.create_payload_index(s.qdrant_collection, field_name=field,
                                       field_schema=qm.PayloadSchemaType.KEYWORD)
            except Exception:
                pass
        for field in ("meta.effective_date", "meta.valid_to"):
            try:
                c.create_payload_index(s.qdrant_collection, field_name=field,
                                       field_schema=qm.PayloadSchemaType.DATETIME)
            except Exception:
                pass
        log.info("qdrant collection '%s' ready (dim=%d)", s.qdrant_collection, dim)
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
    init_qdrant()
    init_postgres()
    init_neo4j()
    init_redis()

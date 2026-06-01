"""Ingestion orchestration: parse -> metadata -> chunk -> embed -> upsert
(vector + graph), detect supersession, invalidate cache topics.

Incremental: only new/changed docs are embedded. No model retraining."""
from __future__ import annotations

from pathlib import Path

from ..chunking import split_document
from ..embeddings import get_embedder
from ..graph import get_graph
from ..logging_utils import get_logger
from ..schema import DocMeta
from ..vectorstore import get_store
from .metadata_extractor import extract_meta
from .parser import parse

log = get_logger("ingest")


def ingest_document(text: str, meta: DocMeta) -> int:
    """Chunk + embed + upsert one already-parsed doc. Returns chunk count."""
    chunks = split_document(text, meta)
    if not chunks:
        return 0
    emb = get_embedder()
    dense, sparse = emb.encode([c.text for c in chunks])
    store = get_store()
    store.upsert(chunks, dense, sparse)
    graph = get_graph()
    for ch in chunks:
        graph.index_chunk(ch)
    # invalidate cache for this topic so stale answers don't linger
    if meta.notification_number or meta.document_type.value == "notification":
        try:
            from ..cache import get_cache

            get_cache().invalidate_topic(meta.title.split()[0] if meta.title else "gst")
        except Exception:
            pass
    log.info("ingested %s -> %d chunks", meta.cite_label(), len(chunks))
    return len(chunks)


def ingest_path(path: Path, source_url: str | None = None) -> int:
    text = parse(path)
    if not text.strip():
        log.warning("empty parse: %s", path)
        return 0
    meta = extract_meta(text, path.name, source_url)
    return ingest_document(text, meta)

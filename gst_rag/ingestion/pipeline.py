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
from .layout import parse_layout
from .metadata_extractor import extract_meta
from .parser import parse

log = get_logger("ingest")


def ingest_document(text: str, meta: DocMeta, doc_head: str | None = None) -> int:
    """Chunk + embed + upsert one already-parsed doc. Returns chunk count.

    `text` may carry layout heading sentinels (from ingestion.layout); the splitter
    strips them. `doc_head` is a clean, marker-free stand-in for the whole document
    used by contextual retrieval; defaults to `text`.
    """
    chunks = split_document(text, meta)
    if not chunks:
        return 0
    # dedup: drop chunks whose normalized text already appeared. Default is PER-DOC
    # (page headers + boilerplate); dedup.cross_doc additionally drops repeats across
    # docs. Skips the graph/embed/upsert work for the dropped repeats entirely.
    from ..config import get_settings

    if get_settings().p("dedup", "enabled", default=True):
        from .dedup import get_deduper

        before = len(chunks)
        chunks = get_deduper().filter_new(chunks)
        if len(chunks) < before:
            log.debug("dedup: kept %d/%d chunks (%d repeats dropped) for %s",
                      len(chunks), before, before - len(chunks), meta.cite_label())
        if not chunks:
            return 0
    # contextual retrieval (flag-gated): prepend a 1-line LLM context to each chunk
    # *before* embedding so the situating sentence is part of the indexed vector.
    from ..chunking.contextual import contextualize

    contextualize(chunks, doc_head or text)
    emb = get_embedder()
    dense, sparse = emb.encode([c.text for c in chunks])
    store = get_store()
    store.upsert(chunks, dense, sparse)
    graph = get_graph()
    for ch in chunks:
        graph.index_chunk(ch)

    # 6.B: extract §2 definitions and update definitions.json incrementally
    try:
        from ..query.definitions import extract_definitions, persist_definitions, _load_defs, _DEFS_PATH
        import json
        new_defs = extract_definitions(chunks)
        if new_defs:
            existing = json.loads(_DEFS_PATH.read_text()) if _DEFS_PATH.exists() else {}
            for term, cids in new_defs.items():
                existing.setdefault(term, [])
                for cid in cids:
                    if cid not in existing[term]:
                        existing[term].append(cid)
            persist_definitions(existing)
    except Exception as e:
        log.debug("definition extraction skipped: %s", e)

    # invalidate cache for this topic so stale answers don't linger
    if meta.notification_number or meta.document_type.value == "notification":
        try:
            from ..cache import get_cache

            get_cache().invalidate_topic(meta.title.split()[0] if meta.title else "gst")
        except Exception:
            pass
    log.debug("ingested %s -> %d chunks", meta.cite_label(), len(chunks))
    return len(chunks)


def ingest_path(path: Path, source_url: str | None = None) -> int:
    text = parse(path)                      # clean text: drives metadata + doc_id hash
    if not text.strip():
        log.warning("empty parse: %s", path)
        return 0
    meta = extract_meta(text, path.name, source_url)

    # 6.C: auto-extract rate tables from notification PDFs
    if path.suffix.lower() == ".pdf":
        try:
            from .rate_tables import extract_rate_tables
            from ..rates.db import get_rates_db

            rate_rows = extract_rate_tables(path, meta)
            if rate_rows:
                # persist_extracted (not upsert): document rates become the authoritative,
                # cross-process source of truth in data/rates_extracted.json; rows with no
                # notification reference are dropped so every served rate traces to a doc.
                get_rates_db().persist_extracted(rate_rows)
        except Exception as e:
            log.debug("rate table extraction skipped for %s: %s", path.name, e)

    # Layout-aware text (font/bold headings marked) drives chunking only; metadata
    # and the content hash stay on clean text so doc_id is stable across the change.
    chunk_text = parse_layout(path) or text
    return ingest_document(chunk_text, meta, doc_head=text)

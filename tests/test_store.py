"""Store get_by_ids — the lookup that lets graph multi-hop fetch linked chunks.

Without this the multi-hop route computed neighbor chunk_ids and threw them away.
"""
from __future__ import annotations

from gst_rag.schema import Chunk, DocMeta, DocType
from gst_rag.vectorstore.qdrant_store import _MemoryStore


def _chunk(cid: str) -> Chunk:
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return Chunk(chunk_id=cid, doc_id="d", text=f"body {cid}", meta=meta)


def _store() -> _MemoryStore:
    s = _MemoryStore()
    chunks = [_chunk("a"), _chunk("b"), _chunk("c")]
    s.upsert(chunks, [[0.1]] * 3, [{}] * 3)
    return s


def test_get_by_ids_returns_requested_and_tags_graph():
    hits = _store().get_by_ids(["a", "c", "missing"])
    assert {h.chunk.chunk_id for h in hits} == {"a", "c"}  # missing id ignored
    assert all(h.source == "graph" for h in hits)


def test_get_by_ids_empty():
    assert _store().get_by_ids([]) == []

"""Offline concurrency and request-cap tests (TASK-3).
Uses the hash-fallback embedder and offline reranker — no GPU, no network."""
import threading
import pytest
from fastapi import HTTPException


def test_embedder_concurrent_encode():
    from gst_rag.embeddings.embedder import get_embedder
    embedder = get_embedder()
    errors = []
    results = []

    def _encode():
        try:
            dense, sparse = embedder.encode(["test legal text about GST section 16"])
            results.append((len(dense), len(sparse)))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_encode) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent encode errors: {errors}"
    assert len(results) == 8
    # All results have the correct embedding dimension
    for dense_len, sparse_len in results:
        assert dense_len == 1  # one text -> one embedding


def test_rerank_concurrent():
    from gst_rag.retrieval.reranker import rerank
    from gst_rag.schema import RetrievalHit, Chunk, DocMeta, DocType

    def _make_hit(text: str) -> RetrievalHit:
        meta = DocMeta(doc_id="test", document_type=DocType.act, title="Test")
        chunk = Chunk(chunk_id="c1", doc_id="test", text=text, chunk_index=0, meta=meta)
        return RetrievalHit(chunk=chunk, score=0.5, source="dense")

    hits = [_make_hit(f"GST section {i} provision text") for i in range(5)]
    errors = []
    results = []

    def _rerank():
        try:
            ranked = rerank("ITC credit section 16", hits, top_n=3)
            results.append(len(ranked))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_rerank) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent rerank errors: {errors}"
    assert len(results) == 8
    for r in results:
        assert r <= 3  # top_n respected


def test_validate_request_caps():
    from gst_rag.api.main import _validate_request, QueryIn, Msg

    # valid request — no raise
    body = QueryIn(query="What is ITC?", history=[])
    _validate_request(body)

    # over-long query
    long_body = QueryIn(query="x" * 2001, history=[])
    with pytest.raises(HTTPException) as exc:
        _validate_request(long_body)
    assert exc.value.status_code == 413
    assert "query" in exc.value.detail.lower()

    # over-long history
    history = [Msg(role="user", content=f"turn {i}") for i in range(25)]
    long_hist = QueryIn(query="short", history=history)
    with pytest.raises(HTTPException) as exc:
        _validate_request(long_hist)
    assert exc.value.status_code == 413
    assert "history" in exc.value.detail.lower()

    # exactly at limit — should not raise
    at_limit = QueryIn(query="x" * 2000, history=[])
    _validate_request(at_limit)  # must not raise

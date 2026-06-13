from gst_rag.retrieval.colbert import _maxsim


def test_maxsim_identical_tokens_high():
    q = [[1.0, 0.0], [0.0, 1.0]]
    d = [[1.0, 0.0], [0.0, 1.0]]
    # each query token finds an exact match -> maxsim == 2.0
    assert abs(_maxsim(q, d) - 2.0) < 1e-9


def test_maxsim_orthogonal_low():
    q = [[1.0, 0.0]]
    d = [[0.0, 1.0]]
    assert abs(_maxsim(q, d) - 0.0) < 1e-9


def test_maxsim_empty():
    assert _maxsim([], [[1.0]]) == 0.0
    assert _maxsim([[1.0]], []) == 0.0


def test_colbert_rerank_noop_when_disabled(monkeypatch):
    from gst_rag.retrieval import colbert
    monkeypatch.setattr(colbert, "enabled", lambda: False)
    from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    hits = [RetrievalHit(chunk=Chunk(chunk_id=f"d::chunk::{i}", doc_id="d",
            text=f"t{i}", meta=meta), score=1.0 - i * 0.1) for i in range(5)]
    out = colbert.colbert_rerank("q", hits, top_n=3)
    assert [h.chunk.chunk_id for h in out] == [h.chunk.chunk_id for h in hits[:3]]

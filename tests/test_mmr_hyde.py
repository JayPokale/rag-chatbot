"""Tests for true MMR selection and multi-HyDE variant count."""
from gst_rag.retrieval import core
from gst_rag.retrieval import hyde
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(i, score, text):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(chunk=Chunk(chunk_id=f"c{i}", doc_id="d", text=text, meta=meta),
                        score=score)


def test_cos():
    assert abs(core._cos([1, 0], [1, 0]) - 1.0) < 1e-9
    assert abs(core._cos([1, 0], [0, 1]) - 0.0) < 1e-9


def test_mmr_prefers_diverse_over_duplicate(monkeypatch):
    # 3 hits: c0 (top score) and c1 (near-duplicate of c0, slightly lower) and c2
    # (lower score but DIFFERENT). MMR with lambda=0.5 should pick c0 then c2 (diverse)
    # over c1 (redundant), even though c1 outscores c2.
    hits = [_hit(0, 1.0, "a"), _hit(1, 0.9, "a"), _hit(2, 0.6, "b")]
    vecs = {"a": [1.0, 0.0], "b": [0.0, 1.0]}

    class _FakeEmb:
        def encode_dense(self, texts):
            return [vecs[t] for t in texts]

    import gst_rag.embeddings as emb_pkg
    monkeypatch.setattr(emb_pkg, "get_embedder", lambda: _FakeEmb())
    out = core.mmr_select(hits, k=2, lam=0.5)
    ids = [h.chunk.chunk_id for h in out]
    assert ids[0] == "c0"          # most relevant first
    assert "c2" in ids and "c1" not in ids  # diverse c2 beats redundant c1


def test_mmr_single_hit():
    h = [_hit(0, 1.0, "x")]
    assert core.mmr_select(h, k=3) == h


def test_hyde_variants_default(monkeypatch):
    monkeypatch.delenv("HYDE_ENABLED", raising=False)
    assert hyde._variants() == 1  # default classic single HyDE


def test_hyde_augment_off_returns_raw(monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "false")
    assert hyde.augment_query("what is ITC") == "what is ITC"

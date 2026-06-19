"""named-provision guaranteed fetch: a named section's chunk is prepended when the
hybrid pool missed it."""
from types import SimpleNamespace
from gst_rag.retrieval import core
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(cid, text="x"):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(chunk=Chunk(chunk_id=cid, doc_id="d", text=text, meta=meta), score=1.0)


def test_merge_prepends_missing_named(monkeypatch):
    qa = SimpleNamespace(sections=["16"], rules=[])
    pool = [_hit("d::chunk::99")]  # hybrid missed §16

    class _G:
        def chunk_ids_for(self, keys): return ["d::chunk::16a"]
    import gst_rag.graph as gp
    import gst_rag.vectorstore as vs
    monkeypatch.setattr(gp, "get_graph", lambda: _G())
    monkeypatch.setattr(vs, "get_store", lambda: SimpleNamespace(get_by_ids=lambda ids: [_hit(i, "section 16 text") for i in ids]))
    out = core._merge_named_provisions(qa, pool)
    assert out[0].chunk.chunk_id == "d::chunk::16a"  # prepended
    assert len(out) == 2


def test_merge_noop_when_nothing_named():
    qa = SimpleNamespace(sections=[], rules=[])
    pool = [_hit("c1")]
    assert core._merge_named_provisions(qa, pool) is pool


def test_merge_skips_already_present(monkeypatch):
    qa = SimpleNamespace(sections=["16"], rules=[])
    pool = [_hit("d::chunk::16a")]  # already have it

    class _G:
        def chunk_ids_for(self, keys): return ["d::chunk::16a"]
    import gst_rag.graph as gp
    monkeypatch.setattr(gp, "get_graph", lambda: _G())
    out = core._merge_named_provisions(qa, pool)
    assert len(out) == 1  # no duplicate

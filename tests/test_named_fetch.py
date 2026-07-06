"""Named-provision guaranteed fetch: a named section's chunks become rerank candidates.

v2 (2026-07-06, Q16 regression class): FULL coverage, not gap-only. The gap-only guard
treated §73 as covered when ANY §73 chunk was in the pool — so "time limit for SCN u/s
73" kept only §73(8) (payment consequences) and the time-limit chunks §73(2)/(10) never
became candidates. Now every missing chunk of a named provision is prepended and the
caller widens the rerank window by the returned count (score everything, displace
nothing)."""
from types import SimpleNamespace
from gst_rag.retrieval import core
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(cid, text="x"):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(chunk=Chunk(chunk_id=cid, doc_id="d", text=text, meta=meta), score=1.0)


class _Graph:
    def __init__(self, ids):
        self._ids = ids

    def chunk_ids_for(self, keys, per_node=None):
        return self._ids[: (per_node or len(self._ids))]


def _fake_store(monkeypatch):
    import gst_rag.vectorstore as vs
    monkeypatch.setattr(
        vs, "get_store",
        lambda: SimpleNamespace(get_by_ids=lambda ids: [_hit(i, "section text") for i in ids]))


def test_merge_prepends_missing_named(monkeypatch):
    qa = SimpleNamespace(sections=["16"], rules=[])
    pool = [_hit("d::chunk::99")]  # hybrid missed §16

    import gst_rag.graph as gp
    monkeypatch.setattr(gp, "get_graph", lambda: _Graph(["d::chunk::16a"]))
    _fake_store(monkeypatch)
    out, n = core._merge_named_provisions(qa, pool)
    assert out[0].chunk.chunk_id == "d::chunk::16a"  # prepended
    assert len(out) == 2 and n == 1


def test_merge_noop_when_nothing_named():
    qa = SimpleNamespace(sections=[], rules=[])
    pool = [_hit("c1")]
    out, n = core._merge_named_provisions(qa, pool)
    assert out is pool and n == 0


def test_merge_skips_already_present(monkeypatch):
    qa = SimpleNamespace(sections=["16"], rules=[])
    pool = [_hit("d::chunk::16a")]  # already have it

    import gst_rag.graph as gp
    monkeypatch.setattr(gp, "get_graph", lambda: _Graph(["d::chunk::16a"]))
    _fake_store(monkeypatch)
    out, n = core._merge_named_provisions(qa, pool)
    assert len(out) == 1 and n == 0  # no duplicate


def test_merge_fetches_missing_subsections_of_partially_present_section(monkeypatch):
    """THE Q16 bug: pool holds §73(8) but not §73(2)/(10). The old gap-only guard said
    '§73 covered' and skipped the fetch; the time-limit chunks never reached the
    cross-encoder and the answer hallucinated '5/10 years'. Missing chunks of a named
    provision must ALWAYS become candidates."""
    qa = SimpleNamespace(sections=["73"], rules=[])
    pool = [_hit("d::chunk::s73-sub8")]  # §73 partially present

    import gst_rag.graph as gp
    monkeypatch.setattr(gp, "get_graph",
                        lambda: _Graph(["d::chunk::s73-sub8", "d::chunk::s73-sub2",
                                        "d::chunk::s73-sub10"]))
    _fake_store(monkeypatch)
    out, n = core._merge_named_provisions(qa, pool)
    ids = {h.chunk.chunk_id for h in out}
    assert "d::chunk::s73-sub2" in ids and "d::chunk::s73-sub10" in ids
    assert n == 2 and len(out) == 3


def test_diversify_relaxes_cap_for_named_provisions(monkeypatch):
    """A question ABOUT §17(5) must not have §17's chunks capped at 3 — the clause
    enumeration the user asked for needs them."""
    import gst_rag.graph as gp

    def _mk(cid, path):
        meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
        ch = Chunk(chunk_id=cid, doc_id="d", text="x", meta=meta, parent_section_path=path)
        return RetrievalHit(chunk=ch, score=1.0)

    hits = [_mk(f"c{i}", "Act > Chapter V > Section 17") for i in range(6)]
    capped = core._diversify(hits, max_per=3, limit=8)
    assert len(capped) == 3                      # default cap
    relaxed = core._diversify(hits, max_per=3, limit=8, named_keys={"s17"})
    assert len(relaxed) == 6                     # asked-for provision is exempt

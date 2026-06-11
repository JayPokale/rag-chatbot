"""Datastore wiring — the in-memory fallback paths must stay correct when the real
servers are down (graceful degradation). Construct the stores directly (not the
cached get_* singletons) so we exercise fallback without touching live embedded data.
"""
from gst_rag.cache.semantic_cache import SemanticCache
from gst_rag.graph.graph_store import GraphStore
from gst_rag.rates.db import RatesDB
from gst_rag.schema import Answer, Chunk, DocMeta, DocType, RateRow


def _chunk(doc_id: str, idx: int, refs: list[str], sec: str | None = None,
           path: str | None = None) -> Chunk:
    meta = DocMeta(doc_id=doc_id, document_type=DocType.act, title="CGST Act",
                   section_number=sec)
    return Chunk(chunk_id=f"{doc_id}::chunk::{idx}", doc_id=doc_id, text="t",
                 parent_section_path=path, cross_refs=refs,
                 content_hash=f"h{doc_id}{idx}", meta=meta)


# ---- Neo4j: in-memory fallback graph (the cross-process fix) ----
def test_graph_inmemory_index_and_neighbors():
    g = GraphStore()                       # neo4j down -> in-memory
    assert g.connected is False
    # node key comes from the PATH (s16/s17), not meta.section_number
    g.index_chunk(_chunk("d1", 0, ["Section 17"], path="Chapter V > Section 16"))
    g.index_chunk(_chunk("d2", 0, [], path="Chapter V > Section 17"))
    assert g.node_count() == 2
    cids = g.neighbors(["s16"], hops=2)    # s16 --refers--> s17
    assert "d2::chunk::0" in cids


def test_graph_node_key_path_based_not_artifact():
    """Regression: node key must come from the breadcrumb path, NOT meta.section_number
    (a whole-PDF artifact like '73' that collapsed every bare-law chunk onto one node).
    Section 16 and Rule 16 must also be distinct nodes (s16 vs r16)."""
    from gst_rag.graph.graph_store import provision_key, canon_ref

    sec16 = _chunk("d1", 0, [], sec="73", path="Chapter V > Section 16")
    rule16 = _chunk("d2", 0, [], sec="73", path="Chapter III > Rule 16")
    assert provision_key(sec16) == "s16"          # path wins over artifact '73'
    assert provision_key(rule16) == "r16"         # section vs rule namespaced
    assert canon_ref("Section 16") == "s16"
    assert canon_ref("rule 42") == "r42"          # 'rule' prefix stripped too

    g = GraphStore()
    g.index_chunk(sec16)
    g.index_chunk(rule16)
    assert g.chunk_ids_for(["s16"]) == ["d1::chunk::0"]
    assert g.chunk_ids_for(["r16"]) == ["d2::chunk::0"]
    assert g.chunk_ids_for(["73"]) == []          # the artifact is no longer a node


def test_graph_replay_is_idempotent():
    g = GraphStore()
    chunks = [_chunk("d1", 0, ["Section 17"], path="Chapter V > Section 16"),
              _chunk("d2", 0, [], path="Chapter V > Section 17")]
    assert g.replay(chunks) == 2
    before = g.node_count()
    g.replay(chunks)                       # replay again
    assert g.node_count() == before        # no duplicate provisions


# ---- Redis: in-memory cache + invalidate_all ----
def test_cache_inmemory_roundtrip_and_invalidate(monkeypatch):
    c = SemanticCache()                    # redis down -> in-memory
    assert c.backend == "memory"
    assert c.search_backend == "memory"
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0, 0.0])
    ans = Answer(query="q", route="provision", text="hi", confidence=0.9)
    c.put("gst rate of cement", None, ans)
    got = c.get("gst rate of cement")      # identical vec -> cosine 1.0 >= threshold
    assert got is not None and got.text == "hi"
    assert c.invalidate_all() == 1
    assert c.get("gst rate of cement") is None


def test_cache_skips_abstained(monkeypatch):
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0])
    c.put("q", None, Answer(query="q", route="provision", text="x", abstained=True))
    assert c.get("q") is None              # abstentions are never cached


# ---- Postgres: in-memory rates fallback ----
def test_rates_inmemory_fallback_and_lookup():
    db = RatesDB()                         # postgres down -> in-memory + seed
    assert db.connected is False
    db.upsert([RateRow(hsn_code="2523", description="cement", cgst=14, sgst=14, igst=28)])
    rows = db.lookup(hsn="2523")
    assert any(r.hsn_code.startswith("2523") for r in rows)


# ---- Qdrant: iter_chunks feeds the graph replay ----
def test_memorystore_iter_chunks():
    from gst_rag.vectorstore.qdrant_store import _MemoryStore

    st = _MemoryStore()
    st.upsert([_chunk("d1", 0, [], sec="16")], [[0.1, 0.2]], [{}])
    assert [c.chunk_id for c in st.iter_chunks()] == ["d1::chunk::0"]


def test_mem_as_of_bitemporal():
    """as_of must return the version in force THEN — even if superseded (inactive) now."""
    from datetime import date

    from gst_rag.vectorstore.qdrant_store import _MemoryStore

    def _dated(doc_id, eff, valid_to, active):
        meta = DocMeta(doc_id=doc_id, document_type=DocType.notification, title="N",
                       effective_date=eff, valid_to=valid_to, is_active=active)
        return Chunk(chunk_id=f"{doc_id}::c::0", doc_id=doc_id, text="t",
                     content_hash=doc_id, meta=meta)

    st = _MemoryStore()
    old = _dated("d_old", date(2017, 7, 1), date(2019, 1, 31), active=False)
    new = _dated("d_new", date(2019, 2, 1), None, active=True)
    st.upsert([old, new], [[0.1], [0.1]], [{}, {}])

    # current law (no as_of): only the active, in-force version
    cur = {h.chunk.doc_id for h in st.search_dense([0.1], 10, {"is_active": True})}
    assert cur == {"d_new"}

    # as of 2018: the OLD version was in force then (inactive-now must not exclude it)
    hist = {h.chunk.doc_id for h in
            st.search_dense([0.1], 10, {"is_active": True, "as_of": date(2018, 6, 1)})}
    assert hist == {"d_old"}

from gst_rag.graph.amendments import extract_amendments, amends_targets


def test_substitute():
    txt = "In section 16 of the principal Act, for the words 'such conditions', the words 'prescribed conditions' shall be substituted."
    ams = extract_amendments(txt)
    assert any(a.action == "substitute" and a.target == "section 16" for a in ams)


def test_omit():
    txt = "In rule 36, sub-rule (4) shall be omitted."
    ams = extract_amendments(txt)
    assert any(a.action == "omit" for a in ams)
    assert "rule 36" in amends_targets(txt) or "sub-rule 4" in amends_targets(txt)


def test_insert():
    txt = "After clause (b), the following clause shall be inserted."
    ams = extract_amendments(txt)
    assert any(a.action == "insert" for a in ams)


def test_no_amendment_plain_text():
    txt = "Every registered person shall be entitled to take input tax credit on inward supplies."
    assert extract_amendments(txt) == []


def test_dedup():
    txt = "section 49 substituted. section 49 substituted again."
    ams = extract_amendments(txt)
    assert len([a for a in ams if a.target == "section 49"]) == 1


# --- graph wiring + POL amendment provenance ---
def _chunk(text, path="Chapter V > Section 16", eff=None, doc="d1"):
    from datetime import date
    from gst_rag.schema import Chunk, DocMeta, DocType
    meta = DocMeta(doc_id=doc, document_type=DocType.notification, title="Amdt Notif",
                   effective_date=eff)
    return Chunk(chunk_id=f"{doc}::chunk::0", doc_id=doc, text=text,
                 parent_section_path=path, meta=meta)


def test_graph_records_amendment():
    from datetime import date
    from gst_rag.graph.graph_store import GraphStore
    g = GraphStore()  # in-memory (no neo4j)
    g.index_chunk(_chunk("In section 16, for 'such' the word 'prescribed' shall be substituted.",
                         eff=date(2020, 1, 1)))
    recs = g.amendments_for(["s16"])
    assert "s16" in recs and recs["s16"][0]["action"] == "substitute"


def test_pol_surfaces_amendment_note(monkeypatch):
    from datetime import date
    from types import SimpleNamespace
    import gst_rag.graph as graph_pkg
    from gst_rag.verify import pol

    class _FakeGraph:
        def amendments_for(self, keys):
            return {"s16": [{"by_doc": "n1", "by_title": "Notif 1/2020",
                             "date": "2020-01-01", "action": "substitute"}]}

    monkeypatch.setattr(graph_pkg, "get_graph", lambda: _FakeGraph())
    hit = _chunk("section 16 text")  # provision_key -> s16 via path
    from gst_rag.schema import RetrievalHit
    rh = RetrievalHit(chunk=hit, score=1.0)
    qa = SimpleNamespace(as_of=date(2021, 1, 1), normalized="q")
    ok, reasons, sev = pol.pol_check([rh], qa, has_citations=True)
    assert sev == "warn" and any("amended" in r for r in reasons)


def test_pol_no_amendment_note_without_asof(monkeypatch):
    from types import SimpleNamespace
    import gst_rag.graph as graph_pkg
    from gst_rag.verify import pol

    class _FakeGraph:
        def amendments_for(self, keys):
            return {"s16": [{"by_doc": "n1", "date": "2020-01-01", "action": "substitute"}]}

    monkeypatch.setattr(graph_pkg, "get_graph", lambda: _FakeGraph())
    rh_chunk = _chunk("section 16 text")
    from gst_rag.schema import RetrievalHit
    rh = RetrievalHit(chunk=rh_chunk, score=1.0)
    qa = SimpleNamespace(as_of=None, normalized="q")  # no as-of -> no amendment noise
    ok, reasons, sev = pol.pol_check([rh], qa, has_citations=True)
    assert sev == "ok" and reasons == []

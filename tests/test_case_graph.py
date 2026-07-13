"""Case-law citation graph: extraction, anchor-intersection ranking, persistence,
and the retrieval wiring. The leg must stay inert (empty, no crash) when the graph
file or reference index is absent — it ships ahead of the server-side build."""
from pathlib import Path

import pytest

from gst_rag.graph.case_graph import CaseGraph, extract_provision_keys
from gst_rag.schema import Chunk, DocMeta, RetrievalHit


# ------------------------------------------------------------------ extraction

def test_extract_basic_section_and_rule():
    text = "The petitioner challenged the order under Section 16(4) of the CGST Act read with Rule 86A of the CGST Rules."
    assert extract_provision_keys(text) == {"s16", "r86a"}


def test_extract_us_ur_shorthand():
    assert extract_provision_keys("penalty u/s 74 and reversal u/r 117") == {"s74", "r117"}


def test_extract_list_continuation():
    keys = extract_provision_keys("Notices issued under Sections 73 and 74 of the CGST Act, 2017")
    assert keys == {"s73", "s74"}


def test_extract_igst_namespace():
    assert extract_provision_keys("place of supply under Section 5(3) of the IGST Act") == {"igst:s5"}


def test_extract_drops_non_gst_statutes():
    text = ("confiscation under section 129 of the Customs Act, 1962 and interest "
            "under section 234B of the Income-tax Act")
    assert extract_provision_keys(text) == set()


def test_extract_number_cap_drops_foreign_unattributed():
    # Income-tax §245 cited without naming its Act: the numeric cap catches it
    assert extract_provision_keys("adjustment under section 245") == set()


def test_extract_subsection_collapses_to_base_and_dedups():
    keys = extract_provision_keys("Section 16, section 16(2) and Section 16(4) were considered")
    assert keys == {"s16"}


def test_extract_letter_suffix():
    assert extract_provision_keys("demand under section 74A of the CGST Act") == {"s74a"}


# --------------------------------------------------------------------- ranking

def _graph():
    return CaseGraph({
        "case_hub": {"title": "Hub v. State", "chunks": ["hub::0", "hub::1", "hub::2"],
                     "cites": ["s16", "s17", "s73", "s74", "r36"]},
        "case_focused": {"title": "Focused v. UOI", "chunks": ["foc::0", "foc::1"],
                         "cites": ["s16"]},
        "case_both": {"title": "Both v. CCE", "chunks": ["both::0", "both::1"],
                      "cites": ["s16", "r86a"]},
        "case_other": {"title": "Other", "chunks": ["oth::0"], "cites": ["s54"]},
    })


def test_anchor_intersection_beats_single_anchor():
    # seeds {s16, r86a}: case_both intersects 2, everything else ≤1 → both first
    ids = _graph().cases_for(["s16", "r86a"], limit=2, per_case=1)
    assert ids[0] == "both::0"


def test_tie_break_prefers_focused_case_over_omnibus():
    # both score 1 on {s16}; the case citing FEWER provisions total wins the tie
    ids = _graph().cases_for(["s16"], limit=3, per_case=1)
    assert ids.index("foc::0") < ids.index("hub::0")


def test_limit_and_per_case_caps():
    ids = _graph().cases_for(["s16"], limit=1, per_case=2)
    assert ids == ["foc::0", "foc::1"]


def test_no_seeds_or_no_match_is_empty():
    g = _graph()
    assert g.cases_for([], limit=5) == []
    assert g.cases_for(["s999"], limit=5) == []


def test_deterministic_output():
    g = _graph()
    assert g.cases_for(["s16", "s54"], limit=4) == g.cases_for(["s16", "s54"], limit=4)


# ----------------------------------------------------------------- persistence

def test_save_load_round_trip(tmp_path: Path):
    g = _graph()
    p = tmp_path / "case_graph.json"
    g.save(p)
    g2 = CaseGraph.load(p)
    assert g2.n_cases() == g.n_cases()
    assert g2.n_edges() == g.n_edges()
    assert g2.cases_for(["s16", "r86a"], limit=1, per_case=1) == ["both::0"]


# --------------------------------------------------------------------- wiring

def _hit(cid: str) -> RetrievalHit:
    meta = DocMeta(doc_id=cid.split("::")[0], document_type="judgment", title="T v. S")
    ch = Chunk(chunk_id=cid, doc_id=meta.doc_id, text="HELD: appeal allowed.", meta=meta)
    return RetrievalHit(chunk=ch, score=0.0, source="graph", origin="primary")


class _FakeRef:
    def get_by_ids(self, ids):
        return [_hit(c) for c in ids]


class _Cfg:
    def __init__(self, **over):
        self.over = over

    def p(self, *keys, default=None):
        return self.over.get("/".join(keys), default)


def test_case_law_hits_marks_reference_origin(monkeypatch):
    import gst_rag.graph.case_graph as cg
    import gst_rag.vectorstore as vs
    from gst_rag.retrieval.core import _case_law_hits

    monkeypatch.setattr(cg, "get_case_graph", lambda: _graph())
    monkeypatch.setattr(vs, "get_ref_store", lambda: _FakeRef())
    hits = _case_law_hits(["s16", "r86a"], _Cfg())
    assert hits and all(h.origin == "reference" for h in hits)
    assert hits[0].chunk.chunk_id == "both::0"


def test_case_law_hits_inert_without_graph_or_flag(monkeypatch):
    import gst_rag.graph.case_graph as cg
    import gst_rag.vectorstore as vs
    from gst_rag.retrieval.core import _case_law_hits

    monkeypatch.setattr(cg, "get_case_graph", lambda: None)
    monkeypatch.setattr(vs, "get_ref_store", lambda: _FakeRef())
    assert _case_law_hits(["s16"], _Cfg()) == []
    monkeypatch.setattr(cg, "get_case_graph", lambda: _graph())
    assert _case_law_hits(["s16"], _Cfg(**{"retrieval/case_graph": False})) == []
    assert _case_law_hits([], _Cfg()) == []


def test_caselaw_query_trigger():
    from gst_rag.retrieval.core import _CASELAW_Q

    assert _CASELAW_Q.search("any case law on blocked credit u/s 17(5)?")
    assert _CASELAW_Q.search("judgments interpreting section 16(4)")
    assert _CASELAW_Q.search("what did the Supreme Court rule on Safari Retreats")
    # 'in case of job work' is NOT a case-law ask (the tester question)
    assert not _CASELAW_Q.search("In case of job work, what is the time limit to return goods?")
    assert not _CASELAW_Q.search("GSTR-1 due date for QRMP")

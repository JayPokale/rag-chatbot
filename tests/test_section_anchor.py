"""Step 2 — concept->section anchoring + subsection-precise rerank boost.

Covers the reproduced failures: "ineligible ITC" must anchor §17(5); an explicit "§9(5)"
must out-rank its near-identical sibling §9(4); and the anchor must NOT hijack
"value of supply" / "place of supply" to a wrong section.
"""
from types import SimpleNamespace

from gst_rag.query.understanding import understand
from gst_rag.retrieval.reranker import _query_refs, _ref_level


def _chunk(path, text):
    return SimpleNamespace(parent_section_path=path, text=text)


# --- subsection-precise ref level ---

def test_ref_level_exact_subsection():
    c = _chunk("Bare Law > Chapter III > Section 9", "[Chapter III > Section 9] (5) The Government may")
    assert _ref_level(c, {"9(5)"}, set()) == 2


def test_ref_level_sibling_subsection_is_lower():
    c = _chunk("Bare Law > Chapter III > Section 9", "[Chapter III > Section 9] (4) The Government may")
    assert _ref_level(c, {"9(5)"}, set()) == 1          # right section, wrong subsection


def test_ref_level_section_only_ref_is_exact():
    c = _chunk("Bare Law > Chapter V > Section 16", "[Chapter V > Section 16] (2) ...")
    assert _ref_level(c, {"16"}, set()) == 2            # no subsection asked -> section match is full


def test_ref_level_no_match():
    c = _chunk("Bare Law > Chapter V > Section 17", "[Chapter V > Section 17] (5) ...")
    assert _ref_level(c, {"9(5)"}, set()) == 0


def test_query_refs_captures_subsection():
    assert _query_refs("explain section 9(5) and u/s 17(5)") == ({"9(5)", "17(5)"}, set())


# --- concept -> section anchoring in understand() ---

def test_ineligible_itc_anchors_17_5():
    qa = understand("Explain ineligible ITC. What section covers it?")
    assert "17(5)" in qa.sections
    assert "section 17(5)" in qa.normalized.lower()


def test_value_of_supply_not_hijacked():
    qa = understand("How is the value of supply determined?")
    assert "7" not in qa.sections                       # must NOT anchor §7 (and §7 not in corpus)


def test_place_of_supply_not_hijacked():
    qa = understand("What is the place of supply for services?")
    assert "7" not in qa.sections


def test_explicit_section_passes_through():
    qa = understand("What does section 9(5) say?")
    assert "9(5)" in qa.sections

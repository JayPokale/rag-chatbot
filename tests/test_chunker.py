from datetime import date

from gst_rag.chunking import split_document
from gst_rag.schema import Chunk, DocMeta, DocType

TEXT = """Section 17 Blocked credits.
(5) Input tax credit shall not be available in respect of motor vehicles.
(a) motor vehicles for transportation of persons subject to section 16 and Rule 42.
Provided that credit is available for further supply.
"""


def test_split_produces_chunks_with_meta():
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="CGST Act",
                   effective_date=date(2019, 2, 1))
    chunks = split_document(TEXT, meta)
    assert chunks
    assert all(c.meta.doc_id == "d1" for c in chunks)


def test_cross_refs_extracted():
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="CGST Act")
    chunks = split_document(TEXT, meta)
    refs = " ".join(r.lower() for c in chunks for r in c.cross_refs)
    assert "16" in refs or "rule 42" in refs


def test_oversized_subsection_lead_not_dropped():
    """Regression: a sub-section's lead before the first DETECTED clause must never
    be silently dropped. §17(5)'s first clause is bracketed '14[(a)' and so escapes
    the clause-cut regex; the real blocked-credit text ('shall not be available ...
    motor vehicles') sat in that lead and used to be discarded when it exceeded the
    carry-as-chapeau size, leaving no chunk that answers 'ITC on motor vehicles'."""
    from gst_rag.chunking.legal_splitter import LegalSplitter

    filler = ("such credit and the conditions thereof as may be prescribed by the "
              "Government on the recommendations of the Council from time to time ")
    body = (
        "Section 17. Apportionment of credit and blocked credits. A\n"
        "(5)  Notwithstanding anything contained in section 16, input tax credit "
        "shall not be available in respect of the following, namely:-\n"
        "14[(a)  motor vehicles for transportation of persons having approved seating "
        "capacity of not more than thirteen persons, except when used for further "
        "supply; " + filler * 6 + "\n"
        "(b)  goods or services received for personal consumption;\n"
        "Provided that credit is available where obligatory under law.\n"
        "Section 18. Availability of credit. A\n"
        "Rule 42. Manner of determination. A\n"
    )
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="CGST Act")
    # small budget forces the (5) sub-section to sub-split (the bug only fires on an
    # over-budget sub-section whose lead exceeds the chapeau-carry size)
    chunks = LegalSplitter(max_tokens=64).split(body, meta)
    joined = " ".join(c.text.lower() for c in chunks)
    assert "motor vehicles for transportation of persons" in joined
    assert "approved seating capacity" in joined
    # and the blocking framing rides WITH the motor-vehicle text in one chunk
    assert any(
        "shall not be available" in c.text.lower() and "motor vehicle" in c.text.lower()
        for c in chunks
    )


def test_amendment_marker_headings_detected():
    """RC-1 regression sentinel (docs/analysis_report.md): footnote/amendment markers on
    a heading ('15Section 51.', '7[Section 74A.', '51[Rule 80.', 'Rule 62. 19[Form…')
    used to defeat the line-start anchor regex — the provision then never got its own
    node (missing §51/§74A/R61/R62/R80/R142) and its body was glued onto the previous
    anchor (the 'Rule 59 indexed as Rule 58' citation drift)."""
    from gst_rag.chunking.legal_splitter import _RULE, _SECTION, LegalSplitter

    positives = [
        (_SECTION, "15Section 51. Tax deduction at source.- ", "51"),
        (_SECTION, "7[Section 74A. Determination of tax not paid or short paid", "74A"),
        (_RULE, "51[Rule 80. Annual return .- ", "80"),
        (_RULE, "17[Rule 61. Form and manner of furnishing of return.- ", "61"),
        (_RULE, "Rule 62. 19[Form and manner of submission of statement and return]. - ", "62"),
        (_RULE, "1[Rule 142. Notice and order for demand of amounts payable under the Act. - ", "142"),
    ]
    for pat, line, num in positives:
        m = pat.search(line)
        assert m and m.group(1) == num, f"missed heading: {line!r}"

    negatives = [
        # a footnote QUOTING the pre-substitution text must not become an anchor
        (_RULE, '"Rule 61. Form and manner of submission of monthly return .- '),
        # mid-line cross-references are not headings
        (_SECTION, "procedure laid down in section 73 or section 74 6[or section 74A.]"),
        (_RULE, "the provisions of rule 42. Reversal shall"),
    ]
    for pat, line in negatives:
        assert not pat.search(line), f"false anchor: {line!r}"

    # end-to-end: the bracketed rule gets its own segment with the right breadcrumb
    meta = DocMeta(doc_id="d1", document_type=DocType.rule, title="CGST Rules")
    body = (
        "Rule 78. Matching of details. Details furnished by the operator shall match.\n"
        "Rule 79. 50[****]\n"
        "51[Rule 80. Annual return .- \n"
        "(1) Every registered person shall furnish an annual return in FORM GSTR-9.\n"
        "Rule 81. Final return. Every registered person shall furnish a final return.\n"
    )
    chunks = LegalSplitter(max_tokens=64).split(body, meta)
    r80 = [c for c in chunks if "Rule 80" in (c.parent_section_path or "")]
    assert r80, "Rule 80 got no segment of its own"
    assert any("GSTR-9" in c.text for c in r80)
    # and the annual-return body did NOT leak into Rule 78's segment
    assert not any("GSTR-9" in c.text for c in chunks
                   if "Rule 78" in (c.parent_section_path or ""))


def test_act_part_boundaries_prefix_chapters():
    """Multi-Act compendium: same-numbered provisions of different Acts must get
    distinct breadcrumbs ('IGST Act > Chapter V > Section 12' vs CGST's §12) — the
    un-namespaced collision made 'time of supply' boost IGST §12 (place of supply)."""
    from gst_rag.chunking.legal_splitter import LegalSplitter

    body = (
        "THE CENTRAL GOODS AND SERVICES TAX ACT, 2017\n"
        "CHAPTER IV : TIME OF SUPPLY\n"
        "Section 12. Time of supply of goods. At the earliest of the invoice date.\n"
        "Section 13. Time of supply of services. At the earliest of the invoice date.\n"
        "THE INTEGRATED GOODS AND SERVICES TAX ACT, 2017\n"
        "CHAPTER V : PLACE OF SUPPLY\n"
        "Section 12. Place of supply of services where location of supplier and recipient "
        "is in India. The place of supply shall be the location of the recipient.\n"
    )
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Bare Law")
    chunks = LegalSplitter(max_tokens=128).split(body, meta)
    paths = {c.parent_section_path for c in chunks}
    cgst12 = [p for p in paths if "Section 12" in p and "CGST Act" in p]
    igst12 = [p for p in paths if "Section 12" in p and "IGST Act" in p]
    assert cgst12, f"no CGST-labelled §12 in {paths}"
    assert igst12, f"no IGST-labelled §12 in {paths}"

    # in-text REFERENCES to an Act (lower/Title case) must not create a boundary
    from gst_rag.chunking.legal_splitter import _ACT_PARTS
    ref = "as defined in the Integrated Goods and Services Tax Act, 2017 (13 of 2017)"
    assert not any(p.search(ref) for p, _ in _ACT_PARTS)


def test_provision_key_act_namespace():
    from gst_rag.graph import act_ns, provision_key

    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Bare Law")

    def _ch(path):
        return Chunk(chunk_id="c1", doc_id="d1", text="x", meta=meta,
                     parent_section_path=path)

    assert provision_key(_ch("Bare Law > CGST Act > Chapter IV > Section 12")) == "s12"
    assert provision_key(_ch("Bare Law > IGST Act > Chapter V > Section 12")) == "igst:s12"
    assert provision_key(_ch("Bare Law > Compensation Act > Chapter IX > Section 7")) == "comp:s7"
    assert act_ns("instruction no 022022 gst dated") == ""   # circulars = default ns


def test_ref_level_act_preference():
    """'section 12' (unqualified) must boost only CGST §12; 'section 12 of IGST act'
    must boost only IGST §12."""
    from gst_rag.retrieval.reranker import _query_act, _ref_level

    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Bare Law")
    cgst = Chunk(chunk_id="c1", doc_id="d1", text="(1) The time of supply", meta=meta,
                 parent_section_path="Bare Law > CGST Act > Chapter IV > Section 12")
    igst = Chunk(chunk_id="c2", doc_id="d1", text="(2) The place of supply", meta=meta,
                 parent_section_path="Bare Law > IGST Act > Chapter V > Section 12")

    assert _query_act("time of supply under section 12") == ""
    assert _query_act("place of supply under section 12 of the IGST act") == "igst:"

    assert _ref_level(cgst, {"12"}, set(), "") == 2
    assert _ref_level(igst, {"12"}, set(), "") == 0        # wrong Act -> no boost
    assert _ref_level(igst, {"12"}, set(), "igst:") == 2
    assert _ref_level(cgst, {"12"}, set(), "igst:") == 0

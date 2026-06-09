from datetime import date

from gst_rag.chunking import split_document
from gst_rag.schema import DocMeta, DocType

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

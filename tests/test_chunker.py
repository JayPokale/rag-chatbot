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

from datetime import date

from gst_rag.schema import Chunk, DocMeta, DocType


def test_cite_label():
    m = DocMeta(
        doc_id="d1", document_type=DocType.act, title="CGST Act 2017",
        section_number="17(5)(a)", effective_date=date(2019, 2, 1),
    )
    label = m.cite_label()
    assert "CGST Act 2017" in label
    assert "Section 17(5)(a)" in label


def test_chunk_id():
    assert Chunk.make_id("doc", 3) == "doc::chunk::3"

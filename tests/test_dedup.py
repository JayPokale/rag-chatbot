"""Cross-doc dedup + chapeau-retaining statute split."""
from datetime import date

from gst_rag.chunking import split_document
from gst_rag.chunking.legal_splitter import LegalSplitter, _norm_for_hash
from gst_rag.ingestion.dedup import Deduper
from gst_rag.schema import DocMeta, DocType, content_hash

SEC = """Section 16 Eligibility and conditions for taking input tax credit.
(2) Registered person shall be entitled to credit only if—
(a) he is in possession of a tax invoice issued by a supplier;
(b) he has received the goods or services or both;
(c) subject to section 41, the tax has actually been paid to the Government;
(d) he has furnished the return under section 39.
Provided that where the goods are received in lots, credit is on the last lot.
"""


def _meta(doc_id: str = "d1", dt: DocType = DocType.act) -> DocMeta:
    return DocMeta(doc_id=doc_id, document_type=dt, title="CGST Act",
                   effective_date=date(2017, 7, 1))


def test_content_hash_set_on_every_chunk():
    chunks = split_document(SEC, _meta())
    assert chunks
    assert all(c.content_hash for c in chunks)


def test_hash_is_normalized():
    # whitespace + case variants of the same text hash identically
    assert content_hash(_norm_for_hash("Provided  THAT x")) == \
        content_hash(_norm_for_hash("provided that   x"))


def test_same_text_diff_doc_same_hash():
    ha = {c.content_hash for c in split_document(SEC, _meta("d1"))}
    hb = {c.content_hash for c in split_document(SEC, _meta("d2"))}
    assert ha == hb  # identical text -> identical hashes regardless of doc_id


def test_deduper_keeps_cross_doc_copies_by_default():
    # same text in two different docs -> BOTH kept (citation diversity). The default
    # policy only dedups within a single document.
    a = split_document(SEC, _meta("d1"))
    b = split_document(SEC, _meta("d2"))  # verbatim quote in another doc
    d = Deduper()  # cross_doc=False
    assert d.filter_new(a) == a
    assert d.filter_new(b) == b
    assert d.dropped == 0


def test_deduper_drops_intra_doc_repeats():
    # the same chunk repeated within ONE doc (header / boilerplate) -> repeat dropped.
    chunks = split_document(SEC, _meta("d1"))
    d = Deduper()  # cross_doc=False
    kept = d.filter_new(chunks + chunks)   # each chunk appears twice, same doc_id
    assert len(kept) == len(chunks)
    assert d.dropped == len(chunks)


def test_deduper_cross_doc_true_drops_other_doc():
    # opt-in cross_doc=True restores corpus-wide "first occurrence wins" dropping.
    a = split_document(SEC, _meta("d1"))
    b = split_document(SEC, _meta("d2"))  # verbatim quote in another doc
    d = Deduper(cross_doc=True)
    assert len(d.filter_new(a)) == len(a)
    assert d.filter_new(b) == []         # every cross-doc repeat dropped
    assert d.dropped == len(b)


def test_deduper_keeps_novel_chunks():
    d = Deduper()
    d.filter_new(split_document(SEC, _meta("d1")))
    novel = split_document("Section 49 Payment of tax. (1) Every deposit shall be "
                           "credited to the electronic cash ledger.", _meta("d2"))
    assert d.filter_new(novel) == novel  # different text survives


def test_chapeau_retained_when_subsection_oversplit():
    sp = LegalSplitter()
    seg = (
        "(2) A registered person shall be entitled to the input tax credit only if— "
        "(a) he is in possession of a valid tax invoice or a debit note duly issued "
        "by a registered supplier in the manner that may be prescribed under the rules; "
        "(b) he has actually received the goods or the services or both as contemplated "
        "under the relevant provisions of the Act and the rules framed thereunder; "
        "(c) the tax charged on such supply has actually been paid to the Government."
    )
    pieces = list(sp._clause_level(seg, budget=55))
    assert len(pieces) >= 2
    # the 'only if' chapeau is carried onto more than one clause, not just the first
    assert sum(1 for p in pieces if "only if" in p.lower()) >= 2


def test_small_subsection_kept_whole():
    sp = LegalSplitter()
    body = "(1) This is one short sub-section. (2) This is another short sub-section."
    pieces = list(sp._statute_subsplit(body, budget=10000))
    assert any("(1)" in p and "short sub-section" in p for p in pieces)

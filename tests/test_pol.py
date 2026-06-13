from datetime import date
from types import SimpleNamespace

from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit
from gst_rag.verify import pol_check


def _hit(eff=None, vto=None):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t",
                   effective_date=eff, valid_to=vto)
    return RetrievalHit(chunk=Chunk(chunk_id="d::chunk::0", doc_id="d", text="x", meta=meta),
                        score=1.0)


def _qa(as_of=None):
    return SimpleNamespace(as_of=as_of, normalized="q")


def test_ok_when_cited_and_no_asof():
    ok, reasons, sev = pol_check([_hit()], _qa(), has_citations=True)
    assert ok and sev == "ok" and reasons == []


def test_warn_when_no_citations():
    ok, reasons, sev = pol_check([_hit()], _qa(), has_citations=False)
    assert ok and sev == "warn" and reasons


def test_block_when_all_stale_for_asof():
    # provision effective 2020 but user asks as-of 2018 -> not yet in force -> block
    h = _hit(eff=date(2020, 1, 1))
    ok, reasons, sev = pol_check([h], _qa(as_of=date(2018, 1, 1)), has_citations=True)
    assert sev == "block" and ok is False and reasons


def test_block_when_superseded_before_asof():
    h = _hit(eff=date(2017, 7, 1), vto=date(2019, 1, 1))
    ok, reasons, sev = pol_check([h], _qa(as_of=date(2020, 1, 1)), has_citations=True)
    assert sev == "block" and ok is False


def test_ok_when_valid_at_asof():
    h = _hit(eff=date(2017, 7, 1), vto=None)
    ok, reasons, sev = pol_check([h], _qa(as_of=date(2020, 1, 1)), has_citations=True)
    assert ok and sev == "ok"


def test_warn_partial_stale():
    valid = _hit(eff=date(2017, 7, 1))
    stale = _hit(eff=date(2025, 1, 1))
    ok, reasons, sev = pol_check([valid, stale], _qa(as_of=date(2020, 1, 1)), has_citations=True)
    assert ok and sev == "warn" and reasons

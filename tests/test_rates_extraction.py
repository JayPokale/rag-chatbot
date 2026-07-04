"""Document-extracted rates are the source of truth; seed is bootstrap-only.

Owner requirement (2026-07-05): no fixed/fabricated rates — rates come from ingested
notifications, persist across processes, cite their document, and support supersede.
"""
from datetime import date

import pytest

from gst_rag.rates.db import RatesDB, _EXTRACTED_PATH
from gst_rag.schema import RateRow


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    # redirect the extracted-rates file to a temp path so tests never touch the real one
    import gst_rag.rates.db as db
    monkeypatch.setattr(db, "_EXTRACTED_PATH", tmp_path / "rates_extracted.json")
    yield


def _row(hsn="8517", desc="Phones", igst=18.0, notif="1/2020", eff="2020-04-01"):
    return RateRow(hsn_code=hsn, description=desc, cgst=igst / 2, sgst=igst / 2, igst=igst,
                   notification_ref=notif, effective_date=date.fromisoformat(eff))


def test_persist_extracted_writes_file_and_memory(monkeypatch):
    import gst_rag.rates.db as db
    d = RatesDB()
    d._conn = None
    d._mem = []
    n = d.persist_extracted([_row()])
    assert n == 1
    assert db._EXTRACTED_PATH.exists()
    assert d._mem_lookup("8517", None, None)[0].igst == 18.0


def test_rate_without_notification_is_dropped():
    d = RatesDB()
    d._conn = None
    d._mem = []
    # no notification_ref and no source_url -> not a traceable rate -> dropped
    row = RateRow(hsn_code="9999", description="mystery", cgst=9, sgst=9, igst=18)
    assert d.persist_extracted([row]) == 0
    assert d._mem == []


def test_supersede_closes_old_row():
    d = RatesDB()
    d._conn = None
    d._mem = []
    d.persist_extracted([_row(igst=18.0, notif="1/2020", eff="2020-04-01")])
    d.persist_extracted([_row(igst=12.0, notif="9/2022", eff="2022-07-18")])
    # current lookup (as_of=None) returns only the still-open row (the 2022 one)
    current = d._mem_lookup("8517", None, None)
    assert len(current) == 1 and current[0].igst == 12.0
    # a point-in-time lookup in 2021 returns the old 18% row (bitemporal)
    old = d._mem_lookup("8517", None, date(2021, 1, 1))
    assert any(r.igst == 18.0 for r in old)


def test_extracted_takes_precedence_over_seed(tmp_path, monkeypatch):
    import gst_rag.rates.db as db
    # write an extracted file, then load a fresh DB -> it must load extracted, NOT seed
    (tmp_path / "rates_extracted.json").write_text(
        '[{"hsn_code":"1111","description":"doc rate","cgst":9,"sgst":9,"igst":18,'
        '"notification_ref":"7/2025","effective_date":"2025-01-01"}]')
    monkeypatch.setattr(db, "_EXTRACTED_PATH", tmp_path / "rates_extracted.json")
    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = []
    d._load_bootstrap()
    assert any(r.hsn_code == "1111" for r in d._mem)         # document rate present
    assert all(r.notification_ref for r in d._mem)           # every loaded row cites a doc


def test_seed_disabled_gives_empty_table(tmp_path, monkeypatch):
    import gst_rag.rates.db as db
    monkeypatch.setattr(db, "_EXTRACTED_PATH", tmp_path / "none.json")
    monkeypatch.setenv("GST_RATES_SEED", "off")
    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = []
    d._load_bootstrap()
    assert d._mem == []                                       # no seed -> empty, no fabrication


def test_answer_cites_notification(monkeypatch):
    from gst_rag.rates.db import get_rates_db
    from gst_rag.rates.text_to_sql import answer_rate_query
    from gst_rag.query.understanding import understand
    get_rates_db().persist_extracted([_row(hsn="8517", desc="Mobile phones",
                                            igst=18.0, notif="03/2020-CT(R)")])
    ans = answer_rate_query(understand("GST rate on mobile phones HSN 8517"))
    assert ans.route == "rate" and not ans.abstained
    assert "Notification 03/2020-CT(R)" in ans.text          # visible document provenance
    assert ans.citations[0].notification_number == "03/2020-CT(R)"

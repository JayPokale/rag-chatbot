"""Q9 regression class (2026-07-06): "GST rate on EVs" answered "130% GST".

Kill chain: Notification 38/2017's "65% of the applicable rate" (leased-vehicle
abatement — a percentage OF a rate) was parsed as rate=65; the extractor's
`cgst = rate if rate > 50` branch made CGST=SGST=65 (total 130%); the row persisted
to rates_extracted.json; and the last-word keyword match ("vehicles") served it for
an ELECTRIC-vehicle question at 0.9 confidence.

Contracts:
1. extraction never emits a rate above the real slab ceiling (40%),
2. "X% of the ... rate" cells are rejected outright,
3. insane rows are refused at persist AND dropped at load (poisoned files self-clean),
4. the rate route abstains when the query's content words don't all match the row —
   falling through to the web tier instead of confidently serving the wrong vehicle.
"""
from datetime import date

import pytest

from gst_rag.ingestion.rate_tables import _parse_rate, _parse_table
from gst_rag.rates.db import RatesDB, _sane
from gst_rag.schema import DocMeta, DocType, RateRow


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    import gst_rag.rates.db as db
    monkeypatch.setattr(db, "_EXTRACTED_PATH", tmp_path / "rates_extracted.json")
    yield


def _meta():
    return DocMeta(doc_id="notif", document_type=DocType.notification,
                   title="rate notification", notification_number="38/2017-IT(R)",
                   effective_date=date(2017, 10, 13))


# --- 1+2: parse-time bounds ---

def test_parse_rate_accepts_real_slabs():
    for raw, want in (("5", 5.0), ("12%", 12.0), ("28 %", 28.0), ("40", 40.0), ("0", 0.0)):
        assert _parse_rate(raw) == want


def test_parse_rate_rejects_above_slab_ceiling():
    assert _parse_rate("65") is None
    assert _parse_rate("130%") is None


def test_parse_rate_rejects_percentage_of_rate():
    # the exact Notification 37/38-2017 phrasing that produced "EVs: 130%"
    assert _parse_rate("65% of the applicable rate") is None
    assert _parse_rate("65 per cent. of the rate") is None


def test_parse_table_never_emits_insane_row():
    table = [
        ["S.No", "Chapter", "Description of goods", "Rate"],
        ["1", "87", "Motor vehicles", "65% of the applicable rate"],
        ["2", "87", "Electrically operated vehicles", "5%"],
    ]
    rows = _parse_table(table, _meta())
    assert len(rows) == 1
    r = rows[0]
    assert r.igst == 5.0 and r.cgst == 2.5 and r.sgst == 2.5   # always halved


# --- 3: persist + load gates ---

def test_persist_refuses_insane_row():
    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = []
    bad = RateRow(hsn_code="87", description="Motor Vehicles", cgst=65, sgst=65, igst=65,
                  notification_ref="38/2017-IT(R)")
    ok = RateRow(hsn_code="87", description="Electrically operated vehicles",
                 cgst=2.5, sgst=2.5, igst=5, notification_ref="12/2019-CT(R)")
    assert d.persist_extracted([bad, ok]) == 1
    assert [r.igst for r in d._mem] == [5]


def test_load_drops_poisoned_rows(tmp_path, monkeypatch):
    """The server's rates_extracted.json already holds the 65+65 row — a restart with
    this code must not serve it."""
    import gst_rag.rates.db as db
    (tmp_path / "rates_extracted.json").write_text(
        '[{"hsn_code":"87","description":"Motor Vehicles","cgst":65,"sgst":65,"igst":65,'
        '"notification_ref":"38/2017-IT(R)"},'
        '{"hsn_code":"87","description":"Electrically operated vehicles","cgst":2.5,'
        '"sgst":2.5,"igst":5,"notification_ref":"12/2019-CT(R)"}]')
    monkeypatch.setattr(db, "_EXTRACTED_PATH", tmp_path / "rates_extracted.json")
    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = []
    d._load_bootstrap()
    assert len(d._mem) == 1 and d._mem[0].igst == 5


def test_sane_checks_component_consistency():
    assert not _sane(RateRow(hsn_code="1", description="x", cgst=9, sgst=9, igst=28))
    assert _sane(RateRow(hsn_code="1", description="x", cgst=14, sgst=14, igst=28))


# --- 4: query-word matching in the rate route ---

def _petrol_row():
    return RateRow(hsn_code="8703",
                   description="Motor cars and motor vehicles (petrol/diesel, passenger)",
                   cgst=14, sgst=14, igst=28, notification_ref="01/2017-CT(R)")


def test_rate_route_abstains_on_partial_keyword_match(monkeypatch):
    """'electrical vehicles' must NOT be answered from the petrol/diesel row just
    because both say 'vehicles' — abstain, so the pipeline falls to the web tier
    (which answered the solar-panel query correctly)."""
    import gst_rag.rates.text_to_sql as t2s
    from gst_rag.query.understanding import understand

    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = [_petrol_row()]
    monkeypatch.setattr(t2s, "get_rates_db", lambda: d)
    ans = t2s.answer_rate_query(understand("What is the GST rate on electrical vehicles (EV)?"))
    assert ans.abstained


def test_rate_route_still_answers_full_match(monkeypatch):
    import gst_rag.rates.text_to_sql as t2s
    from gst_rag.query.understanding import understand

    d = RatesDB.__new__(RatesDB)
    d._conn = None
    d._mem = [RateRow(hsn_code="8517", description="Mobile phones and smartphones",
                      cgst=9, sgst=9, igst=18, notification_ref="03/2020-CT(R)")]
    monkeypatch.setattr(t2s, "get_rates_db", lambda: d)
    ans = t2s.answer_rate_query(understand("What is the GST rate on mobile phones?"))
    assert not ans.abstained
    assert "18% GST" in ans.text

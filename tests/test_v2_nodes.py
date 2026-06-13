"""Tests for the v2 nodes added this pass: clarify, output scan, observability."""
from types import SimpleNamespace

from gst_rag.query.clarify import detect_ambiguity
from gst_rag.query.security import scan_output
from gst_rag import obs


def _qa(raw, sections=None, rules=None, as_of=None):
    return SimpleNamespace(raw=raw, sections=sections or [], rules=rules or [],
                           notifications=[], hsn_codes=[], as_of=as_of)


# --- clarify ---
def test_clarify_bare_topic():
    amb = detect_ambiguity(_qa("ITC"))
    assert amb and amb["chips"] and "input tax credit" in amb["question"].lower()


def test_clarify_refund():
    assert detect_ambiguity(_qa("refund")) is not None


def test_clarify_skips_real_question():
    assert detect_ambiguity(_qa("What conditions must be satisfied to claim input tax credit?")) is None


def test_clarify_skips_when_specific():
    assert detect_ambiguity(_qa("section 16", sections=["16"])) is None


def test_clarify_skips_with_history():
    assert detect_ambiguity(_qa("ITC"), history=[{"role": "user", "content": "earlier"}]) is None


# --- output scan ---
def test_output_scan_redacts_leaked_pii():
    clean, rep = scan_output("Your PAN ABCDE1234F is registered; contact a@b.com")
    assert "ABCDE1234F" not in clean and "a@b.com" not in clean
    assert "PAN" in rep["pii"] and "EMAIL" in rep["pii"]


def test_output_scan_clean_answer_untouched():
    txt = "To claim input tax credit, you must possess a tax invoice under section 16."
    clean, rep = scan_output(txt)
    assert clean == txt and rep["pii"] == [] and rep["leak"] is False


# --- observability ---
def test_obs_records_and_snapshots():
    obs.record("provision", 1200.0, abstained=False, stub=False)
    obs.record("provision", 800.0, abstained=True, stub=False)
    snap = obs.snapshot()
    assert snap["total_queries"] >= 2
    pr = snap["by_route"]["provision"]
    assert pr["count"] >= 2 and pr["latency_p50_ms"] is not None
    assert 0.0 <= pr["abstain_rate"] <= 1.0

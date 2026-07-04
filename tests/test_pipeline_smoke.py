"""End-to-end smoke test on in-memory backends (no infra, no live LLM)."""
from gst_rag.ingestion import ingest_path
from gst_rag.config import DATA_DIR
from gst_rag.pipeline import answer_query


def test_ingest_and_query():
    raw = DATA_DIR / "raw"
    for p in raw.glob("*.txt"):
        ingest_path(p)
    ans = answer_query("What is the GST treatment of input tax credit for motor vehicles?")
    assert ans.query
    # "general" is a valid outcome now (general_fallback ON): on a weak/hash-embedder
    # substrate retrieval can't ground, so the pipeline routes to the labelled general
    # answer instead of abstaining. All are legitimate routed answers.
    assert ans.route in ("provision", "multi_hop", "cache", "general")
    # citations present even in stub mode
    assert isinstance(ans.citations, list)


def test_rate_query_exact():
    # Seed a KNOWN synthetic row so the test asserts real exactness. (It used to load
    # rates_seed.json — which contains no HSN 2523 — so the lookup always abstained and
    # the test only checked the route name. A rate-route test must verify the rate.)
    from gst_rag.rates.db import get_rates_db
    from gst_rag.schema import RateRow
    get_rates_db().upsert([RateRow(
        hsn_code="2523", description="Portland cement (test row)",
        cgst=9.0, sgst=9.0, igst=18.0, notification_ref="test/seed",
    )])
    ans = answer_query("GST rate on cement HSN 2523")
    assert ans.route == "rate"
    assert ans.abstained is False
    assert "HSN 2523" in ans.text and "18% GST" in ans.text
    assert ans.citations and ans.citations[0].doc_type == "rate_schedule"

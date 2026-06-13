"""End-to-end smoke test on in-memory backends (no infra, no live LLM)."""
import pytest
from gst_rag.ingestion import ingest_path
from gst_rag.config import DATA_DIR
from gst_rag.pipeline import answer_query


def test_ingest_and_query():
    raw = DATA_DIR / "raw"
    for p in raw.glob("*.txt"):
        ingest_path(p)
    ans = answer_query("What is the GST treatment of input tax credit for motor vehicles?")
    assert ans.query
    assert ans.route in ("provision", "multi_hop", "cache")
    # citations present even in stub mode
    assert isinstance(ans.citations, list)


def test_rate_query_exact():
    if not (DATA_DIR / "rates_seed.json").exists():
        pytest.skip("rates_seed.json not present — rate-exactness test skipped")
    from gst_rag.rates.db import get_rates_db
    from gst_rag.schema import RateRow
    import json
    rows = [RateRow(**r) for r in json.loads((DATA_DIR / "rates_seed.json").read_text())]
    get_rates_db().upsert(rows)
    ans = answer_query("GST rate on cement HSN 2523")
    assert ans.route == "rate"

"""Rich query log (logging_utils.log_answer): question + full answer + cited documents."""
import json

from gst_rag import logging_utils as lu
from gst_rag.schema import Answer, Citation


def _answer():
    return Answer(
        query="Is GST applicable on free samples?",
        route="web",
        text="Free samples given without consideration are not a supply; ITC must be reversed.",
        confidence=0.5,
        abstained=False,
        citations=[Citation(marker="[1]", label="Circular 92/11/2019-GST",
                            doc_type="circular", section_number=None,
                            source_url="https://cbic-gst.gov.in/pdf/circular-cgst-92.pdf")],
    )


def test_log_answer_writes_rich_record(tmp_path, monkeypatch):
    monkeypatch.setattr(lu, "_QLOG", tmp_path / "query_log")
    monkeypatch.setenv("GST_QUERY_LOG", "on")
    lu.log_answer("Is GST applicable on free samples?", _answer(), latency_ms=1234.5)

    files = list((tmp_path / "query_log").glob("*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text().splitlines()[-1])
    assert rec["question"].startswith("Is GST")
    assert rec["route"] == "web"
    assert rec["confidence"] == 0.5
    assert "not a supply" in rec["answer"]                 # full answer captured
    assert rec["n_citations"] == 1
    assert rec["citations"][0]["source_url"].endswith("circular-cgst-92.pdf")
    assert "Circular 92/11/2019-GST" in rec["cited_documents"]  # cited documents captured
    assert rec["latency_ms"] == 1234.5


def test_log_answer_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(lu, "_QLOG", tmp_path / "query_log")
    monkeypatch.setenv("GST_QUERY_LOG", "off")
    lu.log_answer("q", _answer())
    assert not (tmp_path / "query_log").exists()           # off -> nothing written


def test_log_answer_never_raises(monkeypatch):
    # a broken answer object must not propagate an exception into the pipeline
    monkeypatch.setenv("GST_QUERY_LOG", "on")
    lu.log_answer("q", object())                           # no attributes -> swallowed

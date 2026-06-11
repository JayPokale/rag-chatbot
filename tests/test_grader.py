"""Tests for CRAG grader (6.A)."""
import pytest
from gst_rag.query.understanding import QueryAnalysis
from gst_rag.retrieval.grader import grade, _term_coverage, _provision_covered
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _qa(q: str, sections=None, rules=None) -> QueryAnalysis:
    return QueryAnalysis(
        raw=q, normalized=q,
        sections=sections or [], rules=rules or [],
    )


def _hit(chunk_id: str, text: str = "tax credit section", path: str = "", score: float = 0.8):
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Act")
    ch = Chunk(chunk_id=chunk_id, doc_id="d1", text=text,
               parent_section_path=path, meta=meta)
    return RetrievalHit(chunk=ch, score=score, source="dense")


def test_grade_empty_hits_is_weak():
    qa = _qa("what is itc")
    assert grade([], qa) == "weak"


def test_grade_strong_on_good_hits():
    qa = _qa("what is input tax credit")
    hits = [
        _hit("c1", "input tax credit is allowed under section 16", score=0.9),
        _hit("c2", "section 16 conditions for availing credit", score=0.75),
    ]
    result = grade(hits, qa)
    # With default thresholds (0.0) and term coverage > 0.3, should be strong
    assert result == "strong"


def test_grade_weak_on_named_provision_miss():
    # Query mentions Section 17 but no hit contains Section 17 in path
    qa = _qa("is itc blocked under section 17 for motor vehicles",
             sections=["17"])
    hits = [_hit("c1", "motor vehicles blocked", path="Chapter V > Section 16")]
    # Section 17 named but not in any top-3 hit path → weak
    assert grade(hits, qa) == "weak"


def test_grade_strong_when_provision_covered():
    qa = _qa("what does section 17 say about blocked credit", sections=["17"])
    hits = [
        _hit("c1", "blocked credit motor vehicles",
             path="Chapter V > Section 17 > Apportionment of credit")
    ]
    result = grade(hits, qa)
    assert result == "strong"


def test_grade_weak_on_low_term_coverage():
    qa = _qa("composite supply principal supply bundled transaction")
    # Hits have nothing from the query
    hits = [_hit("c1", "registration address PAN", score=0.7)]
    assert grade(hits, qa) == "weak"


def test_provision_covered_true():
    hit = _hit("c1", "text", path="Chapter IX > Section 17 > (5) Blocked credit")
    assert _provision_covered([hit], {"17"}, set()) is True


def test_provision_covered_false():
    hit = _hit("c1", "text", path="Chapter IX > Section 16 > ITC conditions")
    assert _provision_covered([hit], {"17"}, set()) is False


def test_term_coverage_high():
    hits = [_hit("c1", "input tax credit section sixteen conditions availing")]
    cov = _term_coverage("input tax credit section sixteen", hits)
    assert cov >= 0.5


def test_term_coverage_low():
    hits = [_hit("c1", "registration address form turnover")]
    cov = _term_coverage("blocked credit motor vehicles personal consumption", hits)
    assert cov < 0.3


def test_grade_llm_grade_off_by_default(monkeypatch):
    """LLM grade skipped when llm_grade=false (default). Grade must not call LLM."""
    call_count = []

    def mock_complete(*a, **kw):
        call_count.append(1)
        return "YES"

    from gst_rag.llm import client as c
    # Monkeypatch get_llm to track calls
    original = c.get_llm
    try:
        class FakeLLM:
            is_real = True
            def complete(self, *a, **kw):
                return mock_complete(*a, **kw)
        c._llm_instance = FakeLLM()
        qa = _qa("what is input tax credit")
        hits = [_hit("c1", "input tax credit section 16", score=0.8)]
        grade(hits, qa)
        assert len(call_count) == 0, "LLM must not be called when llm_grade=false"
    finally:
        if hasattr(c, "_llm_instance"):
            del c._llm_instance

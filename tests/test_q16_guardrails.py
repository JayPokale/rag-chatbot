"""Q16 regression class (2026-07-06): retrieval said "excerpts don't contain the time
limits" and the general fallback then confidently asserted the WRONG ones (5/10 years;
actual: order within 3/5 years, notice 3/6 months before that).

Contracts:
1. a GENERAL-tier answer to a provision-specific question that asserts a statutory
   duration supported by neither the question nor the excerpts is killed (abstain),
2. durations actually present in the excerpts (or the question) survive,
3. the general prompts forbid excerpt meta-narration and time-limit guessing.
"""
from types import SimpleNamespace

from gst_rag.pipeline import _general_fallback_answer, _unsupported_durations
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


class _QA:
    as_of = None
    sections = ["73", "74"]
    rules = []


def _hit(text):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(chunk=Chunk(chunk_id="c1", doc_id="d", text=text, meta=meta),
                        score=1.0)


def test_fabricated_time_limit_aborts_general_fallback(monkeypatch):
    import gst_rag.llm.generate as gen
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None, computed=None:
                        "The time limit is 5 years for Section 73 and 10 years for "
                        "Section 74 from the due date of filing the return.")
    ans = _general_fallback_answer(
        "time limit to issue a show cause notice under Section 73 vs 74",
        _QA(), "multi_hop", 0.75, hits=[_hit("(8) pays the said tax along with interest")])
    assert ans is None                    # guess killed -> caller abstains honestly


def test_supported_duration_survives(monkeypatch):
    import gst_rag.llm.generate as gen
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None, computed=None:
                        "The order must issue within 3 years under Section 73.")
    ans = _general_fallback_answer(
        "time limit under Section 73", _QA(), "provision", 0.5,
        hits=[_hit("(10) shall issue the order within three years from the due date")])
    assert ans is not None and ans.route == "general"


def test_duration_matcher_normalises_spelled_out_numbers():
    # statute says "three years"; the model writes "3 years" — that IS supported
    assert not _unsupported_durations("within 3 years", "q",
                                      [_hit("within three years from the due date")])
    # nothing supports "10 years"
    assert _unsupported_durations("within 10 years", "q",
                                  [_hit("within three years from the due date")])


def test_conceptual_questions_unaffected(monkeypatch):
    """No named provision -> the guardrail must not fire (pizza/broad-conceptual class)."""
    import gst_rag.llm.generate as gen

    class _NoSec:
        as_of = None
        sections = []
        rules = []

    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None, computed=None:
                        "Bake at 250C for 12 minutes... let dough rise for 2 days.")
    ans = _general_fallback_answer("how do I make pizza", _NoSec(), "general", 0.15)
    assert ans is not None                # out-of-scope chit stays a normal answer


def test_general_prompts_forbid_meta_narration_and_time_limit_guessing():
    from gst_rag.llm.prompts import GENERAL_GROUNDED_TEMPLATE, SYSTEM_GENERAL
    s = " ".join(SYSTEM_GENERAL.lower().split())
    assert "time limits" in s
    assert "never mention" in s and "excerpts" in s
    t = " ".join(GENERAL_GROUNDED_TEMPLATE.lower().split())
    assert "never mention the excerpts" in t


def test_blend_prompt_demands_enumeration_of_statutory_lists():
    """Q5 regression: 'blocked credits u/s 17(5)' got 'the section defines blocked
    credits' instead of the list."""
    from gst_rag.llm.prompts import SYSTEM_GROUNDED_BLEND
    s = " ".join(SYSTEM_GROUNDED_BLEND.lower().split())
    assert "enumerate every item present in the context" in s

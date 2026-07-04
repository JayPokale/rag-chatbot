"""Grounding contract, v2 (product decision 2026-07-04).

GROUNDED answers must never read as model knowledge:
- blend_mode / general_supplement (model-knowledge prose woven into or appended to a
  cited answer) stay OFF — a grounded answer is corpus-only;
- the grounded system prompt forbids "based on my knowledge"-style framing.

FALLBACK answers (corpus can't ground it) now COME FROM model knowledge — but only
behind an explicit label: route="general", the General banner on top, and the
unsourced-specifics warning when the closed-book answer names provisions/forms.
The reader must always be able to tell which regime produced the answer.
"""
from gst_rag.config import get_settings


def test_general_fallback_on_but_grounded_knobs_off_in_config():
    s = get_settings()
    # corpus miss -> labelled general answer (not a dead-end abstain)
    assert s.p("general_fallback", "enabled", default=False) is True
    # grounded answers stay corpus-only: no model-knowledge blending/supplements
    assert s.p("generation", "blend_mode", default=False) is False
    assert s.p("generation", "general_supplement", default=False) is False


def test_abstain_message_is_honest_last_resort():
    # only shown when even the general fallback can't answer (no live LLM)
    msg = get_settings().p("confidence", "abstain_message", default="")
    assert "could not find" in msg.lower()
    # it must not pretend to be a grounded or general answer
    assert "section" not in msg.lower()


def test_grounded_prompt_forbids_own_knowledge_framing():
    from gst_rag.llm.prompts import SYSTEM_GROUNDED
    s = " ".join(SYSTEM_GROUNDED.lower().split())
    assert "only from the provided context" in s
    assert "never use outside knowledge" in s
    # the prompt explicitly bans the phrasings the product forbids on grounded answers
    assert 'never say "based on my knowledge"' in s


def test_fallback_answer_is_always_labelled(monkeypatch):
    """A model-knowledge answer must carry the General banner + route='general' —
    it may never masquerade as a grounded corpus answer."""
    import gst_rag.llm.generate as gen
    from gst_rag.pipeline import _GENERAL_BANNER, _general_fallback_answer

    class _QA:
        as_of = None

    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "GST is a destination-based consumption tax.")
    ans = _general_fallback_answer("what is GST", _QA(), "provision", 0.2)
    assert ans is not None
    assert ans.route == "general"
    assert ans.text.startswith(_GENERAL_BANNER)
    assert ans.citations == []          # no fabricated citations on model knowledge
    assert ans.disclaimer               # explicit not-from-documents disclaimer


def test_closed_book_specifics_get_flagged(monkeypatch):
    """Closed-book fallback naming a section/form must append the verify-this warning
    (numbers from model memory are unsourced)."""
    import gst_rag.llm.generate as gen
    from gst_rag.pipeline import _SPECIFICS_WARNING, _general_fallback_answer

    class _QA:
        as_of = None

    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "File GSTR-9 under Section 44 by 31 December.")
    ans = _general_fallback_answer("annual return due date", _QA(), "provision", 0.2)
    assert ans is not None and ans.text.endswith(_SPECIFICS_WARNING)

"""Grounding contract, v4 (owner directives 2026-07-06, supersedes the 2026-07-04 v3).

GROUNDED answers now BLEND (owner reversal): the model weaves its own general GST
understanding around the cited context to fill gaps — as ordinary prose, never
labelled ("not necessary to show user that you are using rag+general knowledge").
The hard line that remains: SPECIFIC legal facts (section/rule numbers, rates,
dates, thresholds, forms) must come from the CONTEXT with [n] markers — uncited
prose is general explanation only (see SYSTEM_GROUNDED_BLEND).

FALLBACK answers (corpus can't ground it) come from model knowledge as a PLAIN,
normal response — provenance is carried by METADATA (route + the disclaimer
field), never by banner text or appended ⚠ warnings in the answer body.
"""
from gst_rag.config import get_settings

# phrasings that must never appear in any answer body (grounded OR general)
BANNED = ["general information", "based on llm knowledge", "using general knowledge",
          "based on general knowledge", "answered from general gst knowledge"]


def test_general_fallback_and_blend_on_in_config():
    s = get_settings()
    # corpus miss -> plain general answer (not a dead-end abstain)
    assert s.p("general_fallback", "enabled", default=False) is True
    # grounded answers blend cited context with unlabelled general explanation
    assert s.p("generation", "blend_mode", default=False) is True
    # but no separate appended "supplement" note — one woven answer, not two blocks
    assert s.p("generation", "general_supplement", default=False) is False


def test_blend_prompt_keeps_specifics_cited_and_unlabelled():
    from gst_rag.llm.prompts import SYSTEM_GROUNDED_BLEND
    s = " ".join(SYSTEM_GROUNDED_BLEND.lower().split())
    assert "never state a specific section / rule / rate / date / threshold / form" in s
    assert "do not label it" in s                       # blending is silent
    assert "[n] marker" in s                            # context specifics stay cited


def test_abstain_message_is_honest_last_resort():
    # only shown when even the general fallback can't answer (no live LLM)
    msg = get_settings().p("confidence", "abstain_message", default="")
    assert "could not find" in msg.lower()
    assert "section" not in msg.lower()


def test_grounded_prompt_forbids_own_knowledge_framing():
    from gst_rag.llm.prompts import SYSTEM_GROUNDED
    s = " ".join(SYSTEM_GROUNDED.lower().split())
    assert "only from the provided context" in s
    assert "never use outside knowledge" in s
    assert 'never say "based on my knowledge"' in s


def test_fallback_answer_is_plain_with_metadata_provenance(monkeypatch):
    """General answers are normal prose: no banner, no ⚠ warning blocks. The reader's
    signal is route='general' (UI badge) + the disclaimer metadata field."""
    import gst_rag.llm.generate as gen
    from gst_rag.pipeline import _general_fallback_answer

    class _QA:
        as_of = None

    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None, computed=None:
                        "File GSTR-9 under Section 44 by 31 December.")
    ans = _general_fallback_answer("annual return due date", _QA(), "provision", 0.2)
    assert ans is not None
    assert ans.route == "general"
    assert ans.disclaimer                               # provenance in metadata
    assert ans.citations == []                           # no fabricated citations
    low = ans.text.lower()
    assert all(b not in low for b in BANNED)             # no banner phrasing
    assert "⚠" not in ans.text                           # no appended warning blocks
    assert ans.text.startswith("File GSTR-9")            # body untouched


def test_fallback_forwards_computed_figures(monkeypatch):
    """Hybrid calc+context question that falls to the general tier: the deterministic
    engine's figures must reach general_answer (the LLM re-deriving them was measured
    wrong: ₹4,438.36 became 'Rs 3,000')."""
    import gst_rag.llm.generate as gen
    from gst_rag.pipeline import _general_fallback_answer

    class _QA:
        as_of = None

    seen = {}

    def _spy(q, hits=None, computed=None):
        seen["computed"] = computed
        return "answer using the exact figures"

    monkeypatch.setattr(gen, "general_answer", _spy)
    ans = _general_fallback_answer("hybrid q", _QA(), "provision", 0.3,
                                   computed="interest = 4,438.36 (Section 50)")
    assert ans is not None
    assert seen["computed"] == "interest = 4,438.36 (Section 50)"

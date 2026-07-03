"""Corpus-only grounding contract (RC-2 + product requirement).

Answers must never read as coming from the model's own knowledge:
- the general-knowledge fallback tier is OFF by default (hard-off code default too);
- blend_mode / general_supplement (model-knowledge prose on grounded answers) are OFF;
- the active grounded system prompt forbids "general knowledge"-style framing;
- an unanswerable query produces the honest "not present in the indexed document
  collection" abstain, never a banned "General information" banner.
"""
from gst_rag.config import get_settings


BANNED = ["general information", "based on llm knowledge", "using general knowledge",
          "based on general knowledge"]


def test_fallback_and_blend_are_off_in_config():
    s = get_settings()
    assert s.p("general_fallback", "enabled", default=False) is False
    assert s.p("generation", "blend_mode", default=False) is False
    assert s.p("generation", "general_supplement", default=False) is False


def test_abstain_message_states_absence_from_corpus():
    msg = get_settings().p("confidence", "abstain_message", default="")
    assert "not present in the indexed document collection" in msg
    low = msg.lower()
    assert all(b not in low for b in BANNED)


def test_grounded_prompt_forbids_own_knowledge_framing():
    from gst_rag.llm.prompts import SYSTEM_GROUNDED
    s = " ".join(SYSTEM_GROUNDED.lower().split())
    assert "only from the provided context" in s
    assert "never use outside knowledge" in s
    # the prompt explicitly bans the phrasings the product forbids
    assert 'never say "based on my knowledge"' in s


def test_pipeline_defaults_never_reach_general_answer(monkeypatch):
    """Even with a willing LLM, the default pipeline must not call general_answer."""
    import gst_rag.llm.generate as gen
    from gst_rag.pipeline import _general_fallback_answer

    class _QA:
        as_of = None

    called = {"n": 0}
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: called.__setitem__("n", called["n"] + 1) or "x")
    assert _general_fallback_answer("anything", _QA(), "provision", 0.1) is None
    assert called["n"] == 0

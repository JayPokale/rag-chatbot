"""The practitioner answer-style block (owner spec 2026-07-10) must stay wired into every
answer-producing system prompt — grounded, blend, general fallback, blended fallback.
Guards against a refactor detaching it from one path (the bug would be invisible: answers
still generate, just regress to statute-recitation style)."""
from gst_rag.llm.prompts import (
    PRACTITIONER_STYLE,
    SYSTEM_BLEND_FALLBACK,
    SYSTEM_GENERAL,
    SYSTEM_GROUNDED,
    SYSTEM_GROUNDED_BLEND,
)


def test_style_block_in_every_answer_prompt():
    for prompt in (SYSTEM_GROUNDED, SYSTEM_GROUNDED_BLEND, SYSTEM_GENERAL, SYSTEM_BLEND_FALLBACK):
        assert PRACTITIONER_STYLE in prompt


def test_style_block_keeps_evidence_rules_supreme():
    # the last line is the safety valve: structure never licenses invented specifics
    assert "NEVER override the evidence rules" in PRACTITIONER_STYLE


def test_strip_meta_narration():
    """Leading retrieval-narration is stripped; legal negatives mid-answer survive;
    stripping never empties an answer. Both example leaks were observed live."""
    from gst_rag.pipeline import _strip_meta_narration as strip

    leak1 = ("The provided evidence consists exclusively of Indian GST laws and does "
             "not contain information on UK VAT. Under UK HMRC rules, the threshold is "
             "£90,000.")
    leak2 = ("The provided context is insufficient to explain Section 9(5). "
             "Section 9(5) covers e-commerce operators.")
    keep = "ITC on motor vehicles is blocked [1]. The notification does not cover EVs."
    only_meta = "The provided context is insufficient."

    assert strip(leak1).startswith("Under UK HMRC rules")
    assert strip(leak2).startswith("Section 9(5) covers")
    assert strip(keep) == keep
    assert strip(only_meta) == only_meta  # fail-safe: never return an empty answer

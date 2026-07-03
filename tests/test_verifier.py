"""Verifier tests: JSON parsing, hallucination filtering, lexical fallback.

The point of the verifier rewrite is that a flag only survives if it maps back to
a real sentence in the answer — so the critic cannot inject its own legal opinions
or rewrites. These tests pin that behaviour without hitting the network.
"""
from __future__ import annotations

from gst_rag.llm import verifier
from gst_rag.llm.verifier import _parse_unsupported, _real_flags, verify


class _FakeLLM:
    """Offline LLM so verify() takes the lexical path deterministically."""

    is_real = False

    def complete(self, *a, **k):  # pragma: no cover - never called when is_real False
        raise AssertionError("offline verifier must not call the LLM")


class _StrictSettings:
    """Settings stub that forces strict (non-blend) verification — these tests pin the
    strict 'every ungrounded claim is flagged' contract, independent of the live config's
    generation.blend_mode (which relaxes the verifier to specifics-only)."""

    def p(self, *keys, default=None):
        if keys[-1:] == ("blend_mode",):
            return False
        return default


def _strict(monkeypatch):
    monkeypatch.setattr(verifier, "get_llm", lambda: _FakeLLM())
    monkeypatch.setattr(verifier, "get_settings", lambda: _StrictSettings())


def test_parse_unsupported_clean_json():
    assert _parse_unsupported('{"unsupported": []}') == []
    assert _parse_unsupported('{"unsupported": ["a claim", "b claim"]}') == ["a claim", "b claim"]


def test_parse_unsupported_embedded_in_prose():
    raw = 'Here is my review:\n{"unsupported": ["x"]}\nThanks.'
    assert _parse_unsupported(raw) == ["x"]


def test_parse_unsupported_garbage_returns_none():
    assert _parse_unsupported("the answer looks fine to me") is None
    assert _parse_unsupported('{"unsupported": "not a list"}') is None


def test_real_flags_drops_critic_invention():
    answer = "Input tax credit on motor vehicles is blocked under section 17 [1]."
    # a flag that IS a real answer sentence survives
    real = _real_flags(["Input tax credit on motor vehicles is blocked under section 17"], answer, 0.6)
    assert real
    # a flag the critic invented (not in the answer) is dropped
    invented = _real_flags(["Rule 36 is superseded by Rule 42 per the GST Act"], answer, 0.6)
    assert invented == []


def test_verify_empty_answer_is_ok():
    assert verify("", "any context")["ok"] is True
    assert verify("   ", "ctx")["method"] == "empty"


def test_verify_lexical_path_grounded(monkeypatch):
    monkeypatch.setattr(verifier, "get_llm", lambda: _FakeLLM())
    ctx = "Input tax credit on motor vehicles for transport of persons is blocked under section 17."
    ans = "Input tax credit on motor vehicles is blocked under section 17."
    out = verify(ans, ctx)
    assert out["method"] == "lexical_heuristic"
    assert out["ok"] is True


def test_verify_lexical_path_flags_ungrounded(monkeypatch):
    _strict(monkeypatch)
    ctx = "Section 17 lists blocked credits for motor vehicles."
    ans = "Exporters receive a sovereign zircon subsidy under maritime tariff schedule nine."
    out = verify(ans, ctx)
    assert out["ok"] is False
    assert out["unsupported"]


class _BlendSettings:
    """Forces blend mode -> verifier polices ungrounded SPECIFICS only."""

    def p(self, *keys, default=None):
        if keys[-1:] == ("blend_mode",):
            return True
        return default


def test_blend_mode_allows_uncited_framing(monkeypatch):
    # general framing prose (no section/rate/date) is NOT flagged in blend mode
    monkeypatch.setattr(verifier, "get_llm", lambda: _FakeLLM())
    monkeypatch.setattr(verifier, "get_settings", lambda: _BlendSettings())
    ctx = "Section 17 lists blocked credits for motor vehicles."
    ans = "Think of this as your sales report that buyers rely on for their credit."
    out = verify(ans, ctx)
    assert out["ok"] is True
    assert out["unsupported"] == []


def test_blend_mode_still_flags_ungrounded_specific(monkeypatch):
    # a SPECIFIC not in context (a rate) is still caught even in blend mode
    monkeypatch.setattr(verifier, "get_llm", lambda: _FakeLLM())
    monkeypatch.setattr(verifier, "get_settings", lambda: _BlendSettings())
    ctx = "Section 17 lists blocked credits for motor vehicles."
    ans = "A special 28% cess applies to every motor vehicle purchase under schedule four."
    out = verify(ans, ctx)
    assert out["ok"] is False
    assert out["unsupported"]


def test_is_insufficiency_matches_meta_not_claims():
    assert verifier._is_insufficiency("The context provided does not contain this.")
    assert verifier._is_insufficiency("This cannot be answered based on the sources.")
    assert verifier._is_insufficiency("It is not possible to determine the rate.")
    # plural "do not reference" + text-about-text verb (the multi-hop case)
    assert verifier._is_insufficiency("Rules 40 and 43 do not reference the Income Tax Act.")
    assert not verifier._is_insufficiency("ITC on motor vehicles is blocked under section 17(5).")
    # a real legal claim with 'does not allow' must STILL be checkable, not suppressed
    assert not verifier._is_insufficiency("Section 17 does not allow credit on motor vehicles.")


def test_verify_does_not_flag_honest_abstention(monkeypatch):
    monkeypatch.setattr(verifier, "get_llm", lambda: _FakeLLM())
    ctx = "Section 17 lists blocked credits for motor vehicles."
    ans = ("The context provided does not contain information about depreciation under "
           "the Income Tax Act. This cannot be answered based on the provided sources.")
    out = verify(ans, ctx)
    assert out["ok"] is True
    assert out["unsupported"] == []


def test_verify_still_flags_real_claim_beside_abstention(monkeypatch):
    _strict(monkeypatch)
    ctx = "Section 17 lists blocked credits for motor vehicles."
    ans = ("The context provided does not cover depreciation. "
           "Exporters receive a sovereign zircon subsidy under maritime tariff nine.")
    out = verify(ans, ctx)
    assert out["ok"] is False
    assert any("zircon" in s for s in out["unsupported"])
    assert not any("does not cover" in s for s in out["unsupported"])

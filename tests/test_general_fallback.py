"""General assistant fallback — ON by default (product decision 2026-07-04).

A query the corpus can't ground gets a model-knowledge answer CLEARLY labelled as
general (route="general", banner, no citations) instead of a dead-end abstain.
Grounded answers always win when retrieval passes the gate. These tests exercise
(a) the default-on labelled path, (b) the fail-safe declines (stub/empty/error ->
None so the caller can still abstain honestly), and (c) explicit config-off."""
import gst_rag.llm.generate as gen
import gst_rag.pipeline as pl
from gst_rag.config import get_settings
from gst_rag.pipeline import _GENERAL_BANNER, _general_fallback_answer, answer_query
from gst_rag.schema import Answer


class _QA:
    """Minimal stand-in for QueryAnalysis (helper only reads .as_of)."""
    as_of = None


def test_fallback_on_by_default(monkeypatch):
    # real config: enabled -> a willing LLM produces a labelled general answer
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "GST is a destination-based tax on the supply of goods and services.")
    ans = _general_fallback_answer("what is GST", _QA(), "provision", 0.2)
    assert ans is not None
    assert ans.route == "general"
    assert ans.abstained is False
    assert ans.text.startswith(_GENERAL_BANNER)          # clearly labelled as general info
    assert "destination-based tax" in ans.text
    assert ans.citations == []                            # no fabricated citations


def test_fallback_none_on_stub_so_caller_abstains(monkeypatch):
    # no live LLM -> client returns the stub marker -> fallback declines (caller abstains)
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "[STUB ANSWER — no live LLM configured]\nnothing")
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.2) is None


def test_fallback_none_on_empty(monkeypatch):
    monkeypatch.setattr(gen, "general_answer", lambda q, hits=None: "   ")
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.1) is None


def test_fallback_never_raises(monkeypatch):
    def _boom(q, hits=None):
        raise RuntimeError("llm exploded")
    monkeypatch.setattr(gen, "general_answer", _boom)
    # must swallow the error and return None (caller then abstains), never propagate
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.2) is None


def test_fallback_disabled_via_config(monkeypatch):
    called = {"n": 0}

    def _spy(q, hits=None):
        called["n"] += 1
        return "should not be reached"

    monkeypatch.setattr(gen, "general_answer", _spy)

    class _FakeSettings:
        def p(self, *keys, **kw):
            if keys[:2] == ("general_fallback", "enabled"):
                return False
            return kw.get("default")

    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeSettings())
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.2) is None
    assert called["n"] == 0                               # disabled -> LLM not even called


# --- rate-route miss: falls through to the LABELLED general answer (default on) ---
# The rate branch returns before retrieval, so answer_query is testable with no models.

def test_rate_miss_falls_back_to_labelled_general(monkeypatch):
    monkeypatch.setattr(
        "gst_rag.rates.answer_rate_query",
        lambda qa: Answer(query=qa.raw, route="rate", text="x", confidence=0.0, abstained=True),
    )
    # neutralize the web tier (would attempt a live official-domain fetch on a rate cue)
    monkeypatch.setattr("gst_rag.orchestration.orchestrator.search_official", lambda q: None)
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "Rates were last revised by the GST Council; check CBIC.")
    a = answer_query("what is the gst rate on imported widgets")
    assert a.route == "general"
    assert a.abstained is False
    assert a.text.startswith(_GENERAL_BANNER)             # model knowledge, clearly labelled


def test_rate_miss_abstains_when_llm_dead(monkeypatch):
    # fallback yields nothing (stub LLM) -> honest last-resort abstain, not a fake answer
    monkeypatch.setattr(
        "gst_rag.rates.answer_rate_query",
        lambda qa: Answer(query=qa.raw, route="rate", text="x", confidence=0.0, abstained=True),
    )
    monkeypatch.setattr("gst_rag.orchestration.orchestrator.search_official", lambda q: None)
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "[STUB ANSWER — no live LLM configured]")
    a = answer_query("what is the gst rate on imported widgets")
    assert a.route == "rate"
    assert a.abstained is True
    assert "could not find" in a.text.lower()


def test_rate_hit_unchanged_and_no_fallback(monkeypatch):
    monkeypatch.setattr(
        "gst_rag.rates.answer_rate_query",
        lambda qa: Answer(query=qa.raw, route="rate", text="18%", confidence=0.9, abstained=False),
    )
    calls = {"n": 0}
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: calls.__setitem__("n", calls["n"] + 1) or "x")
    a = answer_query("what is the gst rate on exported gadgets")
    assert a.route == "rate" and a.abstained is False
    assert calls["n"] == 0                                # rate answered -> fallback not used

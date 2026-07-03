"""General assistant fallback — now OPT-IN ONLY (RC-2, docs/analysis_report.md).

The production default is general_fallback.enabled: false — a query the corpus can't
ground gets an honest "not present in the indexed document collection" abstain, never a
model-memory answer. These tests exercise (a) the hard default-off contract and (b) the
legacy opt-in path (explicitly enabled via a settings shim)."""
import gst_rag.llm.generate as gen
import gst_rag.pipeline as pl
from gst_rag.config import get_settings
from gst_rag.pipeline import _GENERAL_BANNER, _general_fallback_answer, answer_query
from gst_rag.schema import Answer


class _QA:
    """Minimal stand-in for QueryAnalysis (helper only reads .as_of)."""
    as_of = None


class _FallbackOn:
    """Settings shim: delegate everything to the real settings, force
    general_fallback.enabled=True for the opt-in path tests."""
    def __init__(self):
        self._real = get_settings()

    def p(self, *keys, default=None):
        if keys == ("general_fallback", "enabled"):
            return True
        return self._real.p(*keys, default=default)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _enable_fallback(monkeypatch):
    monkeypatch.setattr(pl, "get_settings", lambda: _FallbackOn())


def test_fallback_off_by_default(monkeypatch):
    # RC-2 contract: without explicit opt-in, the fallback NEVER produces an answer —
    # even when the LLM would happily reply.
    monkeypatch.setattr(gen, "general_answer", lambda q, hits=None: "a confident memory answer")
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.2) is None


def test_fallback_returns_labelled_answer(monkeypatch):
    _enable_fallback(monkeypatch)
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
    _enable_fallback(monkeypatch)
    # no live LLM -> client returns the stub marker -> fallback declines (caller abstains)
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: "[STUB ANSWER — no live LLM configured]\nnothing")
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.2) is None


def test_fallback_none_on_empty(monkeypatch):
    _enable_fallback(monkeypatch)
    monkeypatch.setattr(gen, "general_answer", lambda q, hits=None: "   ")
    assert _general_fallback_answer("what is GST", _QA(), "provision", 0.1) is None


def test_fallback_never_raises(monkeypatch):
    _enable_fallback(monkeypatch)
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


# --- rate-route miss: with the fallback OFF (default) it must be an HONEST abstain ---
# The rate branch returns before retrieval, so answer_query is testable with no models.

def test_rate_miss_abstains_honestly(monkeypatch):
    monkeypatch.setattr(
        "gst_rag.rates.answer_rate_query",
        lambda qa: Answer(query=qa.raw, route="rate", text="x", confidence=0.0, abstained=True),
    )
    # neutralize the web tier (would attempt a live official-domain fetch on a rate cue)
    monkeypatch.setattr("gst_rag.orchestration.orchestrator.search_official", lambda q: None)
    called = {"n": 0}
    monkeypatch.setattr(gen, "general_answer",
                        lambda q, hits=None: called.__setitem__("n", called["n"] + 1) or "memory answer")
    a = answer_query("what is the gst rate on imported widgets")
    assert a.route == "rate"
    assert a.abstained is True
    assert "not present in the indexed document collection" in a.text
    assert called["n"] == 0                               # model memory never consulted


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

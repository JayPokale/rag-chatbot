"""Blended fallback (2026-07-09): ONE generation over corpus extracts + fetched web page
+ general knowledge, replacing the exclusive summarise->summarise->general tier chain.
No real HTTP or LLM here — providers are mocks and the LLM stays stubbed/unreachable."""
import pytest

from gst_rag.orchestration import set_provider
from gst_rag.orchestration.orchestrator import gather_web
from gst_rag.orchestration.web import OFFICIAL_DOMAINS_DEFAULT, WebResult


class _QA:
    def __init__(self, raw, sections=None, rules=None):
        self.raw = raw
        self.normalized = raw
        self.as_of = None
        self.sections = sections or []
        self.rules = rules or []
        self.notifications = []


class _Cfg:
    def __init__(self, web=False, internet=False, budget=20.0):
        self.web = web
        self.internet = internet
        self.budget = budget

    def p(self, *keys, default=None):
        if keys == ("orchestration", "web_enabled"):
            return self.web
        if keys == ("orchestration", "internet_fallback_enabled"):
            return self.internet
        if keys == ("orchestration", "web_allowlist"):
            return OFFICIAL_DOMAINS_DEFAULT
        if keys == ("orchestration", "web_budget_s"):
            return self.budget
        return default


@pytest.fixture(autouse=True)
def _clean_provider():
    yield
    set_provider(None)


# --- gather_web: fetch-only source picker for the blend path ---

def test_gather_web_disabled_returns_nothing(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg())
    assert gather_web("time of supply of goods", _QA("time of supply of goods")) == (None, None)


def test_gather_web_official_first(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=True, internet=True))
    wr = WebResult(text="official page", url="https://cbic-gst.gov.in/x", fetched_at="t")
    set_provider(lambda q, allow: wr)
    got, tier = gather_web("igst place of supply", _QA("igst place of supply"))
    assert tier == "web"
    assert got.url == wr.url  # search_official may rebuild the result (scan/allowlist)


def test_gather_web_internet_when_official_empty(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=False, internet=True))
    wr = WebResult(text="open web page", url="https://example.com/x", fetched_at="t")
    monkeypatch.setattr("gst_rag.orchestration.orchestrator.search_internet", lambda q: wr)
    got, tier = gather_web("igst place of supply", _QA("igst place of supply"))
    assert tier == "internet"
    assert got is wr


def test_gather_web_skips_trivial_query(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=True, internet=True))
    set_provider(lambda q, allow: WebResult(text="x", url="https://cbic.gov.in", fetched_at="t"))
    assert gather_web("hi", _QA("hi")) == (None, None)


# --- the blended prompt carries all three tiers, trust-ordered ---

def test_blend_prompt_contains_question_web_and_computed():
    from gst_rag.llm.generate import _blend_prompt
    web = WebResult(text="WEBTEXT-MARKER", url="https://example.com/p", fetched_at="t")
    p = _blend_prompt("What is X?", None, web, "COMPUTED=42")
    assert "What is X?" in p
    assert "WEBTEXT-MARKER" in p
    assert "https://example.com/p" in p
    assert "COMPUTED=42" in p
    assert "no relevant extracts" in p  # hits absent -> explicit placeholder


def test_blend_prompt_no_web_placeholder():
    from gst_rag.llm.generate import _blend_prompt
    p = _blend_prompt("What is X?", None, None, None)
    assert "no web source was available" in p


# --- pipeline glue ---

def test_blended_fallback_none_when_llm_stubbed(monkeypatch):
    """Stubbed/unreachable LLM -> None, so the classic chain (and its honest abstain)
    still runs. The blend must never ship a stub body."""
    from gst_rag import pipeline as pl
    monkeypatch.setattr("gst_rag.llm.generate.blended_answer",
                        lambda q, hits=None, web=None, computed=None: "[STUB ANSWER] x")
    qa = _QA("what is the time limit under section 73")
    assert pl._blended_fallback_answer(qa.raw, qa, "provision", 0.2, hits=[]) is None


def test_blended_fallback_builds_answer_with_source_line(monkeypatch):
    from gst_rag import pipeline as pl
    wr = WebResult(text="page body", url="https://cbic-gst.gov.in/igst", fetched_at="2026-07-09")
    monkeypatch.setattr("gst_rag.orchestration.gather_web", lambda q, qa: (wr, "web"))
    monkeypatch.setattr("gst_rag.llm.generate.blended_answer",
                        lambda q, hits=None, web=None, computed=None: "Blended body.")
    qa = _QA("place of supply under igst")
    ans = pl._blended_fallback_answer(qa.raw, qa, "provision", 0.2, hits=[])
    assert ans is not None
    assert ans.route == "web"
    assert ans.confidence >= 0.5
    assert "Source: https://cbic-gst.gov.in/igst" in ans.text
    assert "verify" in ans.disclaimer.lower()


def test_blended_fallback_duration_guardrail(monkeypatch):
    """A provision-specific question must not ship a guessed statutory duration that
    neither the question, the extracts, nor the web page supports."""
    from gst_rag import pipeline as pl
    monkeypatch.setattr("gst_rag.orchestration.gather_web", lambda q, qa: (None, None))
    monkeypatch.setattr(
        "gst_rag.llm.generate.blended_answer",
        lambda q, hits=None, web=None, computed=None:
        "The notice must be issued within three years from the due date.")
    qa = _QA("what is the time limit under section 73", sections=["73"])
    assert pl._blended_fallback_answer(qa.raw, qa, "provision", 0.2, hits=[]) is None


def test_stream_fallback_never_leaks_stub_tokens(monkeypatch):
    """No hits + stubbed LLM: the blend branch must peek-and-drop the stub chunk (no
    token events reach the UI) and the pipeline must end in an honest abstain."""
    import gst_rag.pipeline as pl
    from gst_rag.query.router import Route
    monkeypatch.setattr(pl, "route", lambda qa: Route.provision)  # multi_hop streams its own path
    monkeypatch.setattr(pl, "_retrieve_for_route", lambda qa, r: ([], r.value))
    monkeypatch.setattr(pl, "_crag_loop", lambda hits, qa, r, rn: ([], False))  # no re-retrieve
    monkeypatch.setattr("gst_rag.llm.generate.blended_answer_stream",
                        lambda q, hits=None, web=None, computed=None, emit_think=False:
                        iter([("answer", "[STUB ANSWER] no live LLM")] if emit_think
                             else ["[STUB ANSWER] no live LLM"]))
    monkeypatch.setattr("gst_rag.orchestration.gather_web", lambda q, qa: (None, None))
    # classic chain's general tier must also fail (a live .env LLM would otherwise answer)
    monkeypatch.setattr(pl, "_general_fallback_answer", lambda *a, **k: None)
    events = list(pl.answer_query_stream(
        "What are the conditions for refund of unutilised input tax credit?"))
    assert not any(e["type"] == "token" for e in events), "stub chunk leaked to the UI"
    final = [e for e in events if e["type"] == "final"][-1]["answer"]
    assert final["abstained"] is True

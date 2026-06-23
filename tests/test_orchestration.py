"""Tier-2 orchestration: official-web tool guards + the escalation policy.
Web tool is OFF by default and provider-less, so default behaviour == the general fallback.
Real HTTP is never touched here — the provider is a mock."""
from gst_rag.orchestration import (
    orchestrate_fallback,
    search_official,
    set_provider,
    wants_fresh_facts,
)
from gst_rag.orchestration.web import OFFICIAL_DOMAINS_DEFAULT, WebResult, is_official
from gst_rag.schema import Answer


class _QA:
    def __init__(self, raw):
        self.raw = raw
        self.as_of = None


class _Cfg:
    def __init__(self, web=False, allow=None):
        self.web = web
        self.allow = allow or OFFICIAL_DOMAINS_DEFAULT

    def p(self, *keys, default=None):
        if keys == ("orchestration", "web_enabled"):
            return self.web
        if keys == ("orchestration", "web_allowlist"):
            return self.allow
        return default


def _gen(query, qa, route, conf):
    return Answer(query=query, route="general", text="GEN", confidence=conf, abstained=False)


# --- allowlist guard ---

def test_is_official_allows_official_and_subdomains():
    assert is_official("https://cbic-gst.gov.in/notifications")
    assert is_official("https://www.gst.gov.in/help")


def test_is_official_rejects_openweb_and_lookalikes():
    assert not is_official("https://cleartax.in/s/gst")
    assert not is_official("https://gst.gov.in.evil.com/phish")   # suffix-spoof rejected


# --- web tool is a safe no-op by default ---

def test_search_disabled_by_default():
    set_provider(lambda q, allow: WebResult("x", "https://gst.gov.in/x", "t"))
    try:
        assert search_official("anything") is None        # web_enabled False -> None
    finally:
        set_provider(None)


def test_search_official_when_enabled(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(lambda q, allow: WebResult("portal text", "https://cbic-gst.gov.in/n", "2026-06-23"))
    try:
        r = search_official("latest rate")
        assert r is not None and r.url.endswith("/n") and "portal" in r.text
    finally:
        set_provider(None)


def test_search_drops_non_official_result(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(lambda q, allow: WebResult("blog", "https://cleartax.in/blog", "t"))
    try:
        assert search_official("q") is None                # off-allowlist result dropped
    finally:
        set_provider(None)


# --- escalation policy ---

def test_wants_fresh_facts():
    assert wants_fresh_facts(_QA("latest amendment to rule 14A"))
    assert wants_fresh_facts(_QA("FY 2022-23 rates amended"))
    assert not wants_fresh_facts(_QA("what is input tax credit"))


def test_orchestrate_web_off_is_general_parity():
    # default (web off) -> orchestrate_fallback == general_fn
    a = orchestrate_fallback("latest rate?", _QA("latest rate?"), "rate", 0.2, general_fn=_gen)
    assert a.route == "general" and a.text == "GEN"


def test_orchestrate_web_on_fact_uses_web(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(lambda q, allow: WebResult("portal says X", "https://gst.gov.in/x", "2026-06-23"))
    try:
        a = orchestrate_fallback("latest GST rate?", _QA("latest GST rate?"), "rate", 0.2, general_fn=_gen)
        assert a.route == "web" and "portal says X" in a.text and "gst.gov.in" in a.text
    finally:
        set_provider(None)


def test_orchestrate_web_on_nonfact_skips_web(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(lambda q, allow: WebResult("portal", "https://gst.gov.in/x", "t"))
    try:
        a = orchestrate_fallback("what is ITC", _QA("what is ITC"), "provision", 0.2, general_fn=_gen)
        assert a.route == "general"                        # conceptual -> no web lookup
    finally:
        set_provider(None)


def test_orchestrate_web_on_but_provider_none_is_general(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(None)                                     # enabled but no provider wired
    a = orchestrate_fallback("latest rate?", _QA("latest rate?"), "rate", 0.2, general_fn=_gen)
    assert a.route == "general"                            # no provider -> general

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
    def __init__(self, web=False, internet=False, allow=None, budget=20.0):
        self.web = web
        self.internet = internet
        self.allow = allow or OFFICIAL_DOMAINS_DEFAULT
        self.budget = budget

    def p(self, *keys, default=None):
        if keys == ("orchestration", "web_enabled"):
            return self.web
        if keys == ("orchestration", "internet_fallback_enabled"):
            return self.internet
        if keys == ("orchestration", "web_allowlist"):
            return self.allow
        if keys == ("orchestration", "web_budget_s"):
            return self.budget
        return default


def _gen(query, qa, route, conf, hits=None):
    return Answer(query=query, route="general", text="GEN", confidence=conf, abstained=False)


# --- allowlist guard ---

def test_is_official_allows_official_and_subdomains():
    assert is_official("https://cbic-gst.gov.in/notifications")
    assert is_official("https://www.gst.gov.in/help")


def test_is_official_rejects_openweb_and_lookalikes():
    assert not is_official("https://cleartax.in/s/gst")
    assert not is_official("https://gst.gov.in.evil.com/phish")   # suffix-spoof rejected


# --- web tool: ON by default, but provider-gated ---

def test_search_enabled_by_default_with_provider():
    # Real config: web_enabled is true. With a provider wired, an official result flows.
    set_provider(lambda q, allow: WebResult("portal", "https://gst.gov.in/x", "2026-06-23"))
    try:
        r = search_official("anything")
        assert r is not None and "portal" in r.text
    finally:
        set_provider(None)


def test_search_no_provider_is_noop():
    # conftest clears the provider -> search is a safe no-op even though web is enabled.
    assert search_official("anything") is None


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


def test_orchestrate_web_off_is_general_parity(monkeypatch):
    # web explicitly off -> orchestrate_fallback == general_fn (no web tier)
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=False))
    a = orchestrate_fallback("latest rate?", _QA("latest rate?"), "rate", 0.2, general_fn=_gen)
    assert a.route == "general" and a.text == "GEN"


def test_orchestrate_web_on_fact_uses_web(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    monkeypatch.setattr("gst_rag.llm.generate.web_summarize", lambda q, src, url: src)  # echo source
    set_provider(lambda q, allow: WebResult("portal says X", "https://gst.gov.in/x", "2026-06-23"))
    try:
        a = orchestrate_fallback("latest GST rate?", _QA("latest GST rate?"), "rate", 0.2, general_fn=_gen)
        assert a.route == "web" and "portal says X" in a.text and "gst.gov.in" in a.text
    finally:
        set_provider(None)


def test_orchestrate_web_on_conceptual_now_uses_web(monkeypatch):
    # Policy change 2026-07-05: on a corpus MISS, an official-source lookup beats model
    # memory for ANY substantive question — including conceptual ones like "free samples"
    # that used to skip the web and answer wrongly. So a conceptual miss now tries web.
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    monkeypatch.setattr("gst_rag.llm.generate.web_summarize", lambda q, src, url: src)
    set_provider(lambda q, allow: WebResult("official page text", "https://cbic-gst.gov.in/x", "t"))
    try:
        a = orchestrate_fallback("is GST applicable on free samples",
                                 _QA("is GST applicable on free samples"), "provision", 0.2, general_fn=_gen)
        assert a.route == "web" and "official page text" in a.text
    finally:
        set_provider(None)


def test_should_try_web_broad_but_skips_trivial():
    from gst_rag.orchestration.orchestrator import should_try_web
    assert should_try_web(_QA("is GST applicable on free samples")) is True
    assert should_try_web(_QA("what is ITC")) is True
    assert should_try_web(_QA("hi")) is False              # trivially short -> skip


def test_orchestrate_web_on_but_provider_none_is_general(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    set_provider(None)                                     # enabled but no provider wired
    a = orchestrate_fallback("latest rate?", _QA("latest rate?"), "rate", 0.2, general_fn=_gen)
    assert a.route == "general"                            # no provider -> general


def test_orchestrate_web_answer_is_summarised(monkeypatch):
    # When a live LLM is present, the web answer is the summary, not the raw page dump.
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    monkeypatch.setattr(
        "gst_rag.llm.generate.web_summarize",
        lambda q, src, url: "Rate is 18% per the portal.",
    )
    set_provider(lambda q, allow: WebResult("noisy raw page ... 18% ...", "https://gst.gov.in/x", "2026-06-23"))
    try:
        a = orchestrate_fallback("latest GST rate?", _QA("latest GST rate?"), "rate", 0.2, general_fn=_gen)
        assert a.route == "web" and "Rate is 18% per the portal." in a.text
        assert "noisy raw page" not in a.text             # raw replaced by summary
    finally:
        set_provider(None)


# --- Tier-2.5: open-internet fallback (official miss -> open web -> general) ---

def test_internet_tier_fires_when_official_has_nothing(monkeypatch):
    # provider: nothing on the official allowlist, a hit on the open web (empty allowlist)
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=True, internet=True))
    monkeypatch.setattr("gst_rag.llm.generate.web_summarize", lambda q, src, url: src)
    set_provider(lambda q, allow:
                 None if allow else WebResult("blog explains rule 14A", "https://taxguru.in/x", "t"))
    try:
        a = orchestrate_fallback("what is rule 14A", _QA("what is rule 14A"),
                                 "provision", 0.2, general_fn=_gen)
        assert a.route == "internet"
        assert "blog explains rule 14A" in a.text and "taxguru.in" in a.text
        assert "unofficial" in a.disclaimer.lower()
        assert not a.text.startswith("🌐")            # labelling v3: NO banner in the body
    finally:
        set_provider(None)


def test_internet_tier_disabled_falls_to_general(monkeypatch):
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=True, internet=False))
    set_provider(lambda q, allow:
                 None if allow else WebResult("blog", "https://taxguru.in/x", "t"))
    try:
        a = orchestrate_fallback("what is rule 14A", _QA("what is rule 14A"),
                                 "provision", 0.2, general_fn=_gen)
        assert a.route == "general"                   # tier off -> straight to general
    finally:
        set_provider(None)


def test_official_tier_still_wins_over_internet(monkeypatch):
    # both tiers could answer -> the official one is used (higher trust, tried first)
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(web=True, internet=True))
    monkeypatch.setattr("gst_rag.llm.generate.web_summarize", lambda q, src, url: src)
    set_provider(lambda q, allow:
                 WebResult("portal text", "https://gst.gov.in/x", "t") if allow
                 else WebResult("blog text", "https://taxguru.in/x", "t"))
    try:
        a = orchestrate_fallback("latest rate?", _QA("latest rate?"), "rate", 0.2, general_fn=_gen)
        assert a.route == "web" and "portal text" in a.text
    finally:
        set_provider(None)


def test_internet_tier_skipped_when_web_budget_spent(monkeypatch):
    # budget 0 = the official tier already ate the wall-clock allowance -> the open-web
    # tier is skipped and the chain degrades straight to general (no more stacked
    # network timeouts before the user finally gets an answer).
    cfg = _Cfg(web=True, internet=True, budget=0.0)
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: cfg)
    monkeypatch.setattr("gst_rag.config.get_settings", lambda: cfg)
    set_provider(lambda q, allow:
                 None if allow else WebResult("blog", "https://taxguru.in/x", "t"))
    try:
        a = orchestrate_fallback("what is rule 14A", _QA("what is rule 14A"),
                                 "provision", 0.2, general_fn=_gen)
        assert a.route == "general"
    finally:
        set_provider(None)


def test_search_internet_no_provider_is_noop(monkeypatch):
    from gst_rag.orchestration import search_internet
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings",
                        lambda: _Cfg(internet=True))
    assert search_internet("anything") is None        # conftest cleared the provider


# --- default provider: offline-safe, allowlist-filtering HTTP backend ---

from gst_rag.orchestration.providers import _unwrap, default_web_provider


def test_unwrap_resolves_ddg_redirect():
    href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fcbic-gst.gov.in%2Fnotif&rut=x"
    assert _unwrap(href) == "https://cbic-gst.gov.in/notif"


def test_unwrap_passthrough_direct_url():
    assert _unwrap("https://gst.gov.in/help") == "https://gst.gov.in/help"


def test_default_provider_none_on_network_error(monkeypatch):
    import gst_rag.orchestration.providers as prov

    def boom(query, allow):
        raise RuntimeError("offline")

    monkeypatch.setattr(prov, "_search", boom)
    assert default_web_provider("q", OFFICIAL_DOMAINS_DEFAULT) is None   # never raises


def test_default_provider_returns_official_result(monkeypatch):
    import gst_rag.orchestration.providers as prov

    monkeypatch.setattr(prov, "_search", lambda q, allow: "https://cbic-gst.gov.in/n")
    monkeypatch.setattr(prov, "_fetch_text", lambda url: ("notification text", "https://cbic-gst.gov.in/n"))
    r = default_web_provider("latest notification", OFFICIAL_DOMAINS_DEFAULT)
    assert r is not None and r.url.endswith("/n") and "notification text" in r.text


def test_default_provider_drops_offsite_redirect(monkeypatch):
    import gst_rag.orchestration.providers as prov

    # search returns an official url but a redirect lands off-allowlist -> dropped
    monkeypatch.setattr(prov, "_search", lambda q, allow: "https://gst.gov.in/x")
    monkeypatch.setattr(prov, "_fetch_text", lambda url: ("blog", "https://cleartax.in/blog"))
    assert default_web_provider("q", OFFICIAL_DOMAINS_DEFAULT) is None


def test_default_provider_open_mode_tries_candidates_in_order(monkeypatch):
    import gst_rag.orchestration.providers as prov

    # empty allowlist = open-web mode: first candidate is a dead page, second wins
    monkeypatch.setattr(prov, "_search_open",
                        lambda q, limit=3: ["https://dead.example/x", "https://taxguru.in/y"])

    def fetch(url):
        if "dead.example" in url:
            raise RuntimeError("404")
        return ("useful blog text", url)

    monkeypatch.setattr(prov, "_fetch_text", fetch)
    r = default_web_provider("rule 14A", [])
    assert r is not None and r.url == "https://taxguru.in/y" and "useful blog" in r.text


def test_open_web_skips_junk_hosts():
    from gst_rag.orchestration.providers import _skippable
    assert _skippable("https://www.youtube.com/watch?v=x")
    assert _skippable("https://x.com/somebody/status/1")
    assert _skippable("ftp://weird.example/f")
    assert not _skippable("https://taxguru.in/gst/rule-14a")
    assert not _skippable("https://cleartax.in/s/gst")


# --- web-summary model selection ---

def test_model_id_resolves_alias_and_literal(monkeypatch):
    from gst_rag.llm.client import LLMClient

    monkeypatch.delenv("COEFT_API_KEY", raising=False)     # COEFT lock off for this test
    monkeypatch.delenv("GST_SINGLE_MODEL", raising=False)   # unlocked per-task resolution
    monkeypatch.setenv("GROQ_API_KEY", "k")                # Groq provider -> its namespace
    c = LLMClient()
    assert c._model_id("qwen36") == "qwen/qwen3.6-27b"      # alias -> id
    assert c._model_id("qwen/qwen3.6-27b") == "qwen/qwen3.6-27b"  # literal passthrough
    assert c._model_id("primary") == c.model_primary


def test_model_id_non_groq_provider_resolves_foreign_literals(monkeypatch):
    """2026-07-07 regression: on a self-hosted vLLM (LLM_BASE_URL), web_summarize's Groq
    literal 'qwen/qwen3.6-27b' 404'd -> stub -> the web tier shipped raw page dumps.
    Foreign per-task literals must resolve to the provider's own model."""
    from gst_rag.config import get_settings
    from gst_rag.llm.client import LLMClient

    for var in ("COEFT_API_KEY", "GST_SINGLE_MODEL", "GROQ_API_KEY", "GROQ_API_KEY_2",
                "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-x")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3.6-27B-FP8")
    monkeypatch.setenv("LLM_MODEL_SMALL", "Qwen/Qwen3.6-27B-FP8")
    # LLM_* flow through the lru_cached Settings, unlike the key vars (raw os.getenv):
    # whatever env the FIRST test cached is what the client sees. Locally that cache
    # holds .env's Qwen values (passed by coincidence); on CI it holds bare defaults
    # (red since the test was born). Re-snapshot around the test.
    get_settings.cache_clear()
    try:
        c = LLMClient()
        assert c._model_id("qwen/qwen3.6-27b") == "Qwen/Qwen3.6-27B-FP8"  # foreign -> own
        assert c._model_id("qwen36") == "Qwen/Qwen3.6-27B-FP8"            # alias too
        assert c._model_id("primary") == "Qwen/Qwen3.6-27B-FP8"
    finally:
        get_settings.cache_clear()  # don't leak this test's env snapshot to later tests


def test_keyless_selfhosted_vllm_is_real(monkeypatch):
    """vLLM servers are often keyless (clients send the literal 'EMPTY'). An explicitly
    set LLM_BASE_URL must NOT leave the client in stub mode — 2026-07-07: the server
    pointed at its own vLLM with the default EMPTY key and every answer was
    '[STUB ANSWER…]' (grounded) or a raw web-page dump (web tier)."""
    from gst_rag.llm.client import LLMClient

    for var in ("COEFT_API_KEY", "GST_SINGLE_MODEL", "GROQ_API_KEY", "GROQ_API_KEY_2",
                "OPENROUTER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8000/v1")
    assert LLMClient().is_real


def test_web_tier_skipped_not_raw_dumped_when_summariser_stubbed(monkeypatch):
    """2026-07-07: with the summariser down, the web tier used to answer with raw[:1500]
    of the fetched page (nav bars + boilerplate). It must skip the tier instead so the
    general tier can give a clean answer."""
    monkeypatch.setattr("gst_rag.orchestration.web.get_settings", lambda: _Cfg(web=True))
    monkeypatch.setattr("gst_rag.llm.generate.web_summarize",
                        lambda q, src, url: "[STUB ANSWER] no live LLM")
    set_provider(lambda q, allow: WebResult("Skip to main content T T+ nav junk 5%",
                                            "https://gst.gov.in/x", "t"))
    try:
        a = orchestrate_fallback("GST rate on EV?", _QA("GST rate on EV?"), "rate", 0.2,
                                 general_fn=_gen)
        assert a.route == "general" and "nav junk" not in a.text
    finally:
        set_provider(None)


def test_single_model_lock_forces_every_task(monkeypatch):
    from gst_rag.llm.client import LLMClient

    monkeypatch.delenv("COEFT_API_KEY", raising=False)     # exercise GST_SINGLE_MODEL lock
    monkeypatch.setenv("GST_SINGLE_MODEL", "qwen/qwen3.6-27b")
    c = LLMClient()
    for task in ("primary", "small", "qwen36", "llama-3.3-70b-versatile"):
        assert c._model_id(task) == "qwen/qwen3.6-27b"      # lock overrides all
    # reasoning model -> reasoning_effort="none" auto-applied (no CoT, no empty answer)
    assert c._reff("qwen/qwen3.6-27b") == "none"
    assert c._reff("llama-3.3-70b-versatile") is None          # never sent to llama


def test_coeft_is_sole_provider_and_parses_textcontent(monkeypatch):
    from gst_rag.llm.client import COEFT_BASE, LLMClient

    monkeypatch.setenv("COEFT_API_KEY", "gwk_test")
    monkeypatch.setenv("COEFT_MODEL", "gemma-4-31b")
    # .env may point COEFT_BASE_URL at a local dev tunnel — isolate the test from it
    monkeypatch.delenv("COEFT_BASE_URL", raising=False)
    c = LLMClient()
    assert c.base_url == COEFT_BASE
    assert c.single_model == "gemma-4-31b"       # every task locked onto the one model
    assert c._verify is False                     # self-signed cert
    assert c._fallbacks == []                      # SOLE provider, no Groq/OpenRouter fallback
    assert c._model_id("primary") == "gemma-4-31b" and c._model_id("qwen36") == "gemma-4-31b"
    # non-standard response field: textContent used when content is null
    assert LLMClient._content({"choices": [{"message": {"content": None, "textContent": "hi"}}]}) == "hi"
    assert LLMClient._content({"choices": [{"message": {"content": "std"}}]}) == "std"


def test_web_summarize_uses_configured_model(monkeypatch):
    import gst_rag.llm.generate as gen

    captured = {}

    class _FakeLLM:
        def complete(self, prompt, system=None, model="primary", **kw):
            captured["model"] = model
            captured["kw"] = kw
            return "summary <think>scratch</think>"

    monkeypatch.setattr(gen, "get_llm", lambda: _FakeLLM())
    out = gen.web_summarize("q", "official source text", "https://gst.gov.in/x")
    assert out == "summary"                                  # <think> block stripped
    assert captured["model"] == "qwen/qwen3.6-27b"          # config default, not 70B primary
    # reasoning suppression is now the client's job (reasoning_effort=none), not a
    # per-call kwarg, so web_summarize must NOT pass a reasoning_format.
    assert "reasoning_format" not in captured["kw"]


def test_strip_think_handles_tagged_and_unclosed():
    from gst_rag.llm.generate import _strip_think
    assert _strip_think("<think>plan</think>\n\nThe answer is 18%.") == "The answer is 18%."
    assert _strip_think("noise <think>cut to end (budget)") == "noise"   # unclosed
    assert _strip_think("plain answer") == "plain answer"


def test_provider_extracts_pdf_text():
    # Official circulars are PDFs; the provider must extract their text (not return raw
    # %PDF bytes). Build a tiny PDF in-memory and check extraction.
    import fitz  # PyMuPDF
    from gst_rag.orchestration.providers import _pdf_to_text
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Circular 92: free samples are not a supply without consideration.")
    data = doc.tobytes()
    text = _pdf_to_text(data)
    assert "free samples" in text.lower()
    assert "%PDF" not in text

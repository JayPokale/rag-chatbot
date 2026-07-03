"""4.2 LLM circuit breaker: after N consecutive primary failures the breaker opens and
serves from the fallback chain without re-hitting the primary."""
import gst_rag.llm.client as client_mod
from gst_rag.llm.client import LLMClient


def _make_client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k1")
    monkeypatch.setenv("GROQ_API_KEY_2", "k2")  # gives a fallback entry
    monkeypatch.setenv("LLM_CB_THRESHOLD", "2")
    monkeypatch.setenv("LLM_CB_COOLDOWN", "60")
    monkeypatch.setenv("GST_SINGLE_MODEL", "")
    return LLMClient()


def test_breaker_opens_and_skips_primary(monkeypatch):
    c = _make_client(monkeypatch)
    calls = {"primary": 0, "fallback": 0}

    def fake_post(base_url, api_key, model, *a, **k):
        if api_key == "k1":
            calls["primary"] += 1
            raise RuntimeError("boom")
        calls["fallback"] += 1
        return "ok"

    monkeypatch.setattr(client_mod.LLMClient, "_post", staticmethod(fake_post))

    # threshold=2: two primary failures open the breaker.
    assert c.complete("q1") == "ok"
    assert c.complete("q2") == "ok"
    primary_after_two = calls["primary"]
    # third call: breaker open -> primary skipped, straight to fallback.
    assert c.complete("q3") == "ok"
    assert calls["primary"] == primary_after_two  # no new primary attempt
    assert calls["fallback"] >= 3

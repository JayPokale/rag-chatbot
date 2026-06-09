"""HyDE: generate a hypothetical passage for dense retrieval, with safe fallback."""
import pytest

import gst_rag.llm.client as client_mod
from gst_rag.retrieval import hyde


@pytest.fixture(autouse=True)
def _isolate_hyde_cache(tmp_path, monkeypatch):
    """Point the disk cache at a throwaway file so tests neither read the real
    data/.hyde_cache.json nor pollute it, and start each test with a clean memo."""
    monkeypatch.setenv("HYDE_CACHE_PATH", str(tmp_path / "hyde.json"))
    hyde.hyde_passage.cache_clear()
    yield
    hyde.hyde_passage.cache_clear()


class _Off:
    is_real = False

    def complete(self, *a, **k):  # pragma: no cover - must not be called offline
        raise AssertionError("offline LLM must not be called")


class _On:
    is_real = True

    def __init__(self, txt: str):
        self.txt = txt

    def complete(self, *a, **k):
        return self.txt


def test_hyde_fallback_when_llm_offline(monkeypatch):
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm", lambda: _Off())
    assert hyde.hyde_passage("itc on cars q-offline") is None   # -> raw query upstream


def test_hyde_returns_passage(monkeypatch):
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm",
                        lambda: _On("Input tax credit shall not be available in respect "
                                    "of motor vehicles, except for further supply."))
    out = hyde.hyde_passage("itc on cars q-on")
    assert out and "motor vehicles" in out


def test_hyde_stub_is_none(monkeypatch):
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm", lambda: _On("[STUB ANSWER] no provider"))
    assert hyde.hyde_passage("q-stub") is None


def test_hyde_enabled_env(monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "false")
    assert hyde.enabled() is False
    monkeypatch.setenv("HYDE_ENABLED", "true")
    assert hyde.enabled() is True


def test_augment_query_off_returns_raw(monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "false")
    assert hyde.augment_query("plain query") == "plain query"


def test_augment_query_appends_passage(monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "true")
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm",
                        lambda: _On("Section 17(5) blocks ITC on motor vehicles."))
    out = hyde.augment_query("itc cars q-aug")
    assert out.startswith("itc cars q-aug")     # raw query kept inline
    assert "Section 17(5)" in out               # + statutory passage for rerank


def test_augment_query_raw_when_llm_down(monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "true")
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm", lambda: _Off())
    assert hyde.augment_query("q-aug-down") == "q-aug-down"


def test_hyde_passage_persists_to_disk(monkeypatch):
    """A generated passage is written to disk and served on a later call even when the
    LLM is offline — the throttle-immunity that keeps recall stable on the free tier."""
    monkeypatch.setattr(client_mod, "get_llm",
                        lambda: _On("Section 50: interest on delayed payment of tax is payable."))
    p1 = hyde.hyde_passage("interest on tax q-disk")
    assert p1 and "interest" in p1
    # drop the in-process memo; with the LLM now offline, the disk cache must serve it
    # (_Off.complete raises if called, proving no LLM round-trip happened)
    hyde.hyde_passage.cache_clear()
    monkeypatch.setattr(client_mod, "get_llm", lambda: _Off())
    assert hyde.hyde_passage("interest on tax q-disk") == p1


def test_hyde_does_not_persist_none(monkeypatch):
    """A failed/offline generation must NOT be cached to disk (so it retries later)."""
    monkeypatch.setattr(client_mod, "get_llm", lambda: _Off())
    assert hyde.hyde_passage("never cached q-none") is None
    hyde.hyde_passage.cache_clear()
    # LLM comes back -> now it should generate (disk had nothing)
    monkeypatch.setattr(client_mod, "get_llm", lambda: _On("Now a real passage about tax."))
    assert hyde.hyde_passage("never cached q-none") is not None

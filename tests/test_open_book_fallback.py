"""1.1 open-book general fallback: when low-confidence hits exist, the fallback prompt
must include the retrieved excerpts; with no hits it stays closed-book."""
from types import SimpleNamespace

import gst_rag.llm.generate as gen


class _RecordingLLM:
    def __init__(self):
        self.prompt = None

    def complete(self, prompt, **kw):
        self.prompt = prompt
        return "GST is a destination-based indirect tax."


def _fake_hit(text):
    meta = SimpleNamespace(
        cite_label=lambda: "CGST Section 22",
        effective_date="2017-07-01",
    )
    chunk = SimpleNamespace(parent_text=text, text=text, meta=meta)
    return SimpleNamespace(chunk=chunk, score=0.4, source=None)


def test_open_book_includes_excerpts(monkeypatch):
    rec = _RecordingLLM()
    monkeypatch.setattr(gen, "get_llm", lambda: rec)
    hits = [_fake_hit("Threshold for registration is twenty lakh rupees.")]
    gen.general_answer("what is the threshold limit for registration?", hits=hits)
    assert "Threshold for registration" in rec.prompt
    assert "excerpts" in rec.prompt.lower()


def test_closed_book_has_no_excerpts(monkeypatch):
    rec = _RecordingLLM()
    monkeypatch.setattr(gen, "get_llm", lambda: rec)
    gen.general_answer("what is GST?")
    assert "excerpts" not in rec.prompt.lower()

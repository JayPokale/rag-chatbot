from gst_rag.chunking import contextual


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CONTEXTUAL_RETRIEVAL", raising=False)
    # default config value is false
    assert contextual.enabled() is False


def test_env_override_true(monkeypatch):
    monkeypatch.setenv("CONTEXTUAL_RETRIEVAL", "true")
    assert contextual.enabled() is True


def test_contextualize_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("CONTEXTUAL_RETRIEVAL", raising=False)
    from gst_rag.schema import Chunk, DocMeta, DocType
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="t")
    ch = Chunk(chunk_id="d1::chunk::0", doc_id="d1", text="(b) tax paid", meta=meta)
    n = contextual.contextualize([ch], "doc head")
    assert n == 0
    assert ch.text == "(b) tax paid"  # unchanged when off


def _mk(i, text, path="Bare Law > CGST Act > Chapter V > Section 17"):
    from gst_rag.schema import Chunk, DocMeta, DocType
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="t")
    return Chunk(chunk_id=f"d1::chunk::{i}", doc_id="d1", text=text, meta=meta,
                 parent_section_path=path)


class _FakeLLM:
    is_real = True
    def __init__(self, reply="Context line for Section 17(5) blocked credit."):
        self.reply, self.calls = reply, 0
    def complete(self, prompt, **kw):
        self.calls += 1
        if callable(self.reply):
            return self.reply(prompt)
        return self.reply


def test_contextualize_annotates_with_breadcrumb(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTEXTUAL_RETRIEVAL", "true")
    monkeypatch.setenv("CONTEXTUAL_WORKERS", "2")
    monkeypatch.setattr(contextual, "_CACHE_PATH", tmp_path / "ctx.json")
    seen_prompts = []
    def _reply(prompt):
        seen_prompts.append(prompt)
        return "This is §17(5) CGST blocked-credit text."
    fake = _FakeLLM(_reply)
    monkeypatch.setattr("gst_rag.llm.client.get_llm", lambda: fake)
    chunks = [_mk(0, "(a) motor vehicles..."), _mk(1, "(b) food and beverages...")]
    n = contextual.contextualize(chunks, "GST Bare Law compendium")
    assert n == 2
    assert all(c.text.startswith("This is §17(5)") for c in chunks)
    # the model saw the breadcrumb, not just the doc head
    assert any("Chapter V > Section 17" in p for p in seen_prompts)


def test_contextualize_cache_reused_no_new_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTEXTUAL_RETRIEVAL", "true")
    monkeypatch.setattr(contextual, "_CACHE_PATH", tmp_path / "ctx.json")
    fake = _FakeLLM()
    monkeypatch.setattr("gst_rag.llm.client.get_llm", lambda: fake)
    contextual.contextualize([_mk(0, "(a) motor vehicles...")], "doc")
    first_calls = fake.calls
    # same original text -> cache hit -> zero further LLM calls
    contextual.contextualize([_mk(0, "(a) motor vehicles...")], "doc")
    assert fake.calls == first_calls


def test_contextualize_strict_raises_on_dead_llm(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setenv("CONTEXTUAL_RETRIEVAL", "true")
    monkeypatch.delenv("CONTEXTUAL_STRICT", raising=False)   # default = strict
    monkeypatch.setattr(contextual, "_CACHE_PATH", tmp_path / "ctx.json")
    class _Dead:
        is_real = False
    monkeypatch.setattr("gst_rag.llm.client.get_llm", lambda: _Dead())
    with pytest.raises(RuntimeError, match="no live LLM"):
        contextual.contextualize([_mk(0, "x")], "doc")
    # non-strict degrades to a skip
    monkeypatch.setenv("CONTEXTUAL_STRICT", "false")
    assert contextual.contextualize([_mk(0, "x")], "doc") == 0


def test_contextualize_strict_raises_on_high_failure_rate(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setenv("CONTEXTUAL_RETRIEVAL", "true")
    monkeypatch.setenv("CONTEXTUAL_WORKERS", "2")
    monkeypatch.delenv("CONTEXTUAL_STRICT", raising=False)
    monkeypatch.setattr(contextual, "_CACHE_PATH", tmp_path / "ctx.json")
    fake = _FakeLLM("[STUB ANSWER — throttled]")            # every call fails
    monkeypatch.setattr("gst_rag.llm.client.get_llm", lambda: fake)
    chunks = [_mk(i, f"clause text {i}") for i in range(25)]  # >=20 attempts
    with pytest.raises(RuntimeError, match="failing hard"):
        contextual.contextualize(chunks, "doc")

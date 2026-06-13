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

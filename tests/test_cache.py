"""Tests for semantic cache metadata match (4.3)."""
import pytest
from gst_rag.cache.semantic_cache import SemanticCache, _meta_eq
from gst_rag.schema import Answer


def _ans(text: str = "answer text") -> Answer:
    return Answer(query="q", route="provision", text=text, confidence=0.9)


def test_meta_eq_both_none():
    assert _meta_eq(None, None) is True


def test_meta_eq_mixed_none():
    assert _meta_eq(None, {"route": "provision"}) is False
    assert _meta_eq({"route": "provision"}, None) is False


def test_meta_eq_equal_dicts():
    m = {"route": "provision", "sections": ["16"], "rules": [], "as_of": None}
    assert _meta_eq(m, m.copy()) is True


def test_meta_eq_different_as_of():
    a = {"route": "provision", "sections": [], "rules": [], "as_of": "2021-01-01"}
    b = {"route": "provision", "sections": [], "rules": [], "as_of": "2024-06-01"}
    assert _meta_eq(a, b) is False


def test_cache_hit_same_meta(monkeypatch):
    """Same text + same meta → cache hit."""
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0, 0.0])
    meta = {"route": "provision", "sections": ["16"], "rules": [], "as_of": None}
    ans = _ans()
    c.put("query about itc", meta, ans)
    got = c.get("query about itc", meta)
    assert got is not None
    assert got.text == ans.text


def test_cache_miss_different_as_of(monkeypatch):
    """Same text, different as_of → cache miss."""
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0, 0.0])
    meta_a = {"route": "provision", "sections": ["16"], "rules": [], "as_of": "2021-01-01"}
    meta_b = {"route": "provision", "sections": ["16"], "rules": [], "as_of": "2024-06-01"}
    c.put("query about itc", meta_a, _ans("answer 2021"))
    got = c.get("query about itc", meta_b)
    assert got is None


def test_cache_miss_legacy_entry_no_meta(monkeypatch):
    """Legacy entry (stored without meta=None) must never match a meta-carrying get."""
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0, 0.0])
    # Simulate legacy: store with None meta
    c.put("query", None, _ans("legacy"))
    # New get with a real meta dict → miss (legacy can't satisfy the meta check)
    meta = {"route": "provision", "sections": [], "rules": [], "as_of": None}
    got = c.get("query", meta)
    assert got is None


def test_cache_miss_real_meta_on_legacy_get(monkeypatch):
    """Entry stored with meta, get without meta → miss (mismatch)."""
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [1.0, 0.0, 0.0])
    meta = {"route": "provision", "sections": [], "rules": [], "as_of": None}
    c.put("query", meta, _ans())
    got = c.get("query", None)
    assert got is None


def test_cache_exact_repeat_hits(monkeypatch):
    """Exact repeat (same text, same meta) is a cache hit."""
    c = SemanticCache()
    monkeypatch.setattr(c, "_vec", lambda q: [0.5, 0.5, 0.0])
    meta = {"route": "rate", "sections": [], "rules": [], "as_of": None}
    ans = _ans("rate answer")
    c.put("gst on cement", meta, ans)
    got = c.get("gst on cement", meta)
    assert got is not None and got.text == "rate answer"


def test_diversify_provision_route(monkeypatch):
    """_diversify caps per-provision chunks at max_per."""
    from gst_rag.retrieval.core import _diversify
    from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit

    def _hit(cid: str, path: str) -> RetrievalHit:
        meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Act")
        ch = Chunk(chunk_id=cid, doc_id="d1", text="t", parent_section_path=path, meta=meta)
        return RetrievalHit(chunk=ch, score=1.0, source="dense")

    hits = [_hit(f"s16::chunk::{i}", "Chapter V > Section 16") for i in range(5)]
    result = _diversify(hits, max_per=3, limit=10)
    assert len(result) == 3

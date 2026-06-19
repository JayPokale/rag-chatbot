"""Dual-index (primary statute + secondary reference/case-law) wiring.

The heavy end-to-end merge is covered by a manual smoke; here we lock the pure,
infra-free invariants so the single-index default can never silently regress."""
from __future__ import annotations

import importlib
import os

from gst_rag.config import get_settings
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit
from gst_rag.retrieval.core import _reference_preference
import gst_rag.vectorstore.qdrant_store as qs


def _hit(cid, score, origin):
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(chunk=Chunk(chunk_id=cid, doc_id="d", text="x", meta=meta),
                        score=score, origin=origin)


def test_reference_preference_soft_demote_and_resort():
    """A close-call reference hit is demoted below statute; a much-better one survives."""
    # case (0.62) vs statute (0.60): demote case -> statute wins the close call
    out = _reference_preference([_hit("case", 0.62, "reference"), _hit("stat", 0.60, "primary")])
    assert out[0].chunk.chunk_id == "stat"
    # a strongly-relevant case (0.95) still beats a weak statute (0.50)
    out2 = _reference_preference([_hit("stat", 0.50, "primary"), _hit("case", 0.95, "reference")])
    assert out2[0].chunk.chunk_id == "case"


def test_reference_preference_noop_without_reference():
    hits = [_hit("a", 0.9, "primary"), _hit("b", 0.8, "primary")]
    assert _reference_preference(hits) == hits  # untouched when no reference hits


def _fresh_settings():
    get_settings.cache_clear()
    return get_settings()


def test_ref_store_none_when_unset(monkeypatch):
    """No QDRANT_PATH_REF -> get_ref_store() is None -> single-index behaviour."""
    monkeypatch.delenv("QDRANT_PATH_REF", raising=False)
    _fresh_settings()
    qs.get_ref_store.cache_clear()
    assert qs.get_ref_store() is None


def test_settings_expose_ref_fields(monkeypatch):
    monkeypatch.setenv("QDRANT_PATH_REF", "/tmp/some_ref_index")
    s = _fresh_settings()
    assert s.qdrant_path_ref == "/tmp/some_ref_index"
    # collection defaults to the primary's unless overridden
    assert s.qdrant_collection_ref == s.qdrant_collection
    get_settings.cache_clear()


def test_reference_config_defaults():
    s = _fresh_settings()
    assert s.p("retrieval", "reference_enabled", default=None) is True
    assert float(s.p("retrieval", "reference_weight", default=1.0)) < 1.0  # statute stays dominant


def test_store_parent_text_env_gate(monkeypatch):
    """STORE_PARENT_TEXT=0 disables the big payload field; default keeps it on."""
    monkeypatch.setenv("STORE_PARENT_TEXT", "0")
    assert qs._store_parent_text() is False
    monkeypatch.setenv("STORE_PARENT_TEXT", "1")
    assert qs._store_parent_text() is True
    monkeypatch.delenv("STORE_PARENT_TEXT", raising=False)
    assert qs._store_parent_text() is True  # config default

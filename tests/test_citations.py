"""Citation label resolution: OCR-garbled paths must still yield distinct, non-echo
labels (the Rule 86A 'X — X' bug)."""
from __future__ import annotations

import gst_rag.llm.section_render as sr
from gst_rag.citations.resolver import (
    _cite_label, _echoes, _para_num, _provision, _section_from_path, resolve_citations,
)
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit

DOC_ID = "guidelines-on-rule-86a-abc123def456"


def _hit(path: str, idx: int, doc_id: str = DOC_ID) -> RetrievalHit:
    meta = DocMeta(doc_id=doc_id, document_type=DocType.circular, title="cBEC garbled")
    ch = Chunk(chunk_id=f"{doc_id}::chunk::{idx}", doc_id=doc_id,
               text="body about rule 86a", parent_section_path=path, meta=meta)
    return RetrievalHit(chunk=ch, score=1.0)


def test_para_num_extracts_from_garbled_path():
    assert _para_num("Guidelines on Rule 86A > 3.1.1 garble") == "3.1.1"
    assert _para_num("X > 3.3.1 ©") == "3.3.1"
    assert _para_num("Guidelines on Rule 86A > o t lr rl") == ""


def test_echoes():
    assert _echoes("Guidelines on Rule 86A", "Guidelines On Rule 86A")
    assert not _echoes("Rule 86A", "Guidelines On Rule 86A")


def test_section_from_path_prefers_breadcrumb():
    # per-chunk section comes from the path, not the doc-level '73' artifact
    assert _section_from_path("CGST Act > Chapter V > Section 17", "73") == "17"
    assert _section_from_path("CGST Act > Chapter VIII > Rule 42", "73") == "42"
    assert _section_from_path("Guidelines on Rule 86A > 3.1.1 garble", "73") == "86A"
    # no provision in the path -> fall back to the doc-level value
    assert _section_from_path("Some Title > Introduction", "9") == "9"


def test_provision_uses_para_when_leaf_garbled():
    m = DocMeta(doc_id=DOC_ID, document_type=DocType.circular, title="g")
    # leaf has mojibake -> rejected; root echoes doc -> skipped; paragraph number wins
    assert _provision("Guidelines on Rule 86A > 3.1.1 ©", m) == "¶3.1.1"


def test_cite_label_drops_pure_echo(monkeypatch):
    monkeypatch.setattr(sr, "cached_title", lambda *a, **k: None)
    did = "guidelines-on-provisional-attachment-abc123def456"
    m = DocMeta(doc_id=did, document_type=DocType.circular, title="g")
    ch = Chunk(chunk_id="x::chunk::0", doc_id=did, text="t",
               parent_section_path="Guidelines on Provisional Attachment", meta=m)
    # provision would echo the doc name -> dropped, doc shown alone (never 'X — X')
    assert _cite_label(ch) == "Guidelines On Provisional Attachment"


def test_resolve_citations_unique_labels(monkeypatch):
    monkeypatch.setattr(sr, "cached_title", lambda *a, **k: None)
    hits = [
        _hit("Guidelines on Rule 86A > 3.1.1 ©", 0),
        _hit("Guidelines on Rule 86A > 3.3.1 ©", 1),
        _hit("Guidelines on Rule 86A > o t lr rl", 2),
    ]
    labels = [c.label for c in resolve_citations("see [1] [2] [3]", hits)]
    assert len(labels) == 3
    assert len(set(labels)) == 3                      # all visually distinct
    assert any("¶3.1.1" in l for l in labels)
    assert any("¶3.3.1" in l for l in labels)
    assert "Guidelines On Rule 86A — Guidelines On Rule 86A" not in labels


def test_resolve_citations_disambiguates_identical(monkeypatch):
    monkeypatch.setattr(sr, "cached_title", lambda *a, **k: None)
    # identical garbled path, no para number -> same base label -> must be split
    hits = [_hit("Guidelines on Rule 86A > o t lr rl", 0),
            _hit("Guidelines on Rule 86A > o t lr rl", 1)]
    labels = [c.label for c in resolve_citations("see [1] [2]", hits)]
    assert len(set(labels)) == 2

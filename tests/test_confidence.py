"""Confidence gate: calibrated path unchanged, uncalibrated path no longer collapses.

The bug: with no rerank model loaded, hits carry raw RRF fusion scores (~0.016),
the old formula multiplied that tiny number through and every offline query fell
under the abstain threshold. The fix scores on scale-invariant separation when the
scorer looks uncalibrated, while leaving the production (cross-encoder) path exact.
"""
from __future__ import annotations

from gst_rag.llm.confidence import score_confidence
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(score: float, i: int) -> RetrievalHit:
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    chunk = Chunk(chunk_id=f"c{i}", doc_id="d", text="x", meta=meta)
    return RetrievalHit(chunk=chunk, score=score, source="rerank")


def _hits(*scores: float) -> list[RetrievalHit]:
    return [_hit(s, i) for i, s in enumerate(scores)]


def test_calibrated_formula_unchanged():
    # explicit regression pin: 0.6*top + 0.25*spread + 0.15*coverage
    # top=0.9, spread=0.5, coverage=min(2/4,1)=0.5 -> 0.54 + 0.125 + 0.075 = 0.74
    assert abs(score_confidence(_hits(0.9, 0.4)) - 0.74) < 1e-6


def test_calibrated_strong_top_passes_gate():
    assert score_confidence(_hits(0.98, 0.18, 0.13)) > 0.45


def test_uncalibrated_rrf_strong_winner_not_collapsed():
    # raw RRF: old formula -> ~0.01 (always abstains). new -> separation-based.
    assert score_confidence(_hits(0.0328, 0.016, 0.016)) > 0.45


def test_uncalibrated_rrf_no_winner_abstains():
    # all tied -> no separation -> low confidence -> abstain (correct)
    assert score_confidence(_hits(0.016, 0.016, 0.016)) < 0.45


def test_empty_hits_zero():
    assert score_confidence([]) == 0.0


# --- origin-aware abstain gate: case-law (reference index) gets a lower floor ---

def _ohit(score: float, origin: str) -> RetrievalHit:
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    chunk = Chunk(chunk_id="c", doc_id="d", text="x", meta=meta)
    return RetrievalHit(chunk=chunk, score=score, source="rerank", origin=origin)


def test_reference_dominated_decided_by_top_hit():
    from gst_rag.llm.confidence import reference_dominated
    assert reference_dominated([_ohit(0.5, "reference")]) is True
    assert reference_dominated([_ohit(0.5, "primary")]) is False
    assert reference_dominated([]) is False


def test_statute_gate_strict_caselaw_gate_relaxed():
    from gst_rag.llm.confidence import should_abstain
    # 0.32 confidence: statute abstains (< 0.45), case-law passes (>= 0.30 floor)
    assert should_abstain(0.32, reference_dominated=False) is True
    assert should_abstain(0.32, reference_dominated=True) is False
    # genuinely weak (0.16) still abstains even for case-law (< 0.30)
    assert should_abstain(0.16, reference_dominated=True) is True
    # a strong score passes regardless
    assert should_abstain(0.50, reference_dominated=False) is False

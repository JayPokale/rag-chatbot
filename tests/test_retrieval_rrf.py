"""Tests for weighted RRF (4.1) — equal weights identity + flipped weights flip."""
import pytest
from gst_rag.retrieval.hybrid import _rrf
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(cid: str, score: float = 1.0) -> RetrievalHit:
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="Test")
    chunk = Chunk(chunk_id=cid, doc_id="d1", text=f"text {cid}", meta=meta)
    return RetrievalHit(chunk=chunk, score=score, source="dense")


def test_equal_weights_identity():
    """Equal weights (1.0, 1.0) must produce the same ranked order as unweighted RRF."""
    hits_a = [_hit("c1"), _hit("c2"), _hit("c3")]
    hits_b = [_hit("c2"), _hit("c1"), _hit("c3")]

    equal = _rrf([(hits_a, 1.0), (hits_b, 1.0)])
    # c1 is rank-0 in A, rank-1 in B → score = 1/61 + 1/62
    # c2 is rank-1 in A, rank-0 in B → score = 1/62 + 1/61
    # c1 and c2 are tied; c3 lower
    equal_ids = [h.chunk.chunk_id for h in equal]
    assert set(equal_ids[:2]) == {"c1", "c2"}
    assert equal_ids[2] == "c3"


def test_flipped_weights_flip_order():
    """Dense-only (weight 1,0) must rank dense-top first; sparse-only (0,1) ranks sparse-top."""
    # In list_a c1 is best; in list_b c2 is best
    dense_hits = [_hit("c1"), _hit("c2"), _hit("c3")]
    sparse_hits = [_hit("c2"), _hit("c1"), _hit("c3")]

    # Heavily weight dense
    dense_heavy = _rrf([(dense_hits, 10.0), (sparse_hits, 1.0)])
    assert dense_heavy[0].chunk.chunk_id == "c1"

    # Heavily weight sparse
    sparse_heavy = _rrf([(dense_hits, 1.0), (sparse_hits, 10.0)])
    assert sparse_heavy[0].chunk.chunk_id == "c2"


def test_hit_in_both_lists_sums_weighted_contributions():
    """A hit appearing in both lists gets both weighted contributions summed."""
    shared = _hit("shared")
    hits_a = [shared]
    hits_b = [shared]
    result = _rrf([(hits_a, 2.0), (hits_b, 3.0)])
    assert len(result) == 1
    assert result[0].chunk.chunk_id == "shared"
    expected = 2.0 / 61 + 3.0 / 61
    assert abs(result[0].score - expected) < 1e-9


def test_empty_lists():
    """Empty inputs must return empty output without errors."""
    assert _rrf([]) == []
    assert _rrf([([], 1.0)]) == []
    assert _rrf([([], 1.0), ([], 1.0)]) == []

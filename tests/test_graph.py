"""Tests for graph multi-chunk nodes (4.2)."""
import pytest
from gst_rag.graph.graph_store import GraphStore
from gst_rag.schema import Chunk, DocMeta, DocType


def _chunk(doc_id: str, idx: int, refs: list, path: str | None = None) -> Chunk:
    meta = DocMeta(doc_id=doc_id, document_type=DocType.act, title="CGST Act")
    return Chunk(
        chunk_id=f"{doc_id}::chunk::{idx}",
        doc_id=doc_id,
        text="t",
        parent_section_path=path,
        cross_refs=refs,
        content_hash=f"h{doc_id}{idx}",
        meta=meta,
    )


def test_multi_chunk_provision_returns_multiple_ids():
    """A provision with 3 ingested chunks returns >1 id from chunk_ids_for (capped at per_node)."""
    g = GraphStore()
    assert not g.connected
    # 3 chunks all with parent path in Section 16
    for i in range(3):
        g.index_chunk(_chunk(f"d{i}", 0, [], path="Chapter V > Section 16"))
    ids = g.chunk_ids_for(["s16"], per_node=3)
    assert len(ids) == 3
    assert ids == [f"d{i}::chunk::0" for i in range(3)]


def test_multi_chunk_capped_at_per_node():
    """per_node=2 returns at most 2 ids for a provision with 5 chunks."""
    g = GraphStore()
    for i in range(5):
        g.index_chunk(_chunk(f"d{i}", 0, [], path="Chapter V > Section 17"))
    ids = g.chunk_ids_for(["s17"], per_node=2)
    assert len(ids) == 2


def test_replay_twice_no_duplicates():
    """Replaying the same chunks twice must not duplicate chunk_ids in a provision node."""
    g = GraphStore()
    chunks = [
        _chunk("d1", 0, [], path="Chapter V > Section 16"),
        _chunk("d1", 1, [], path="Chapter V > Section 16"),
    ]
    g.replay(chunks)
    before = g.chunk_ids_for(["s16"])
    g.replay(chunks)  # idempotent
    after = g.chunk_ids_for(["s16"])
    assert before == after
    assert len(after) == len(set(after))  # no duplicates


def test_neighbors_fan_out_capped():
    """Neighbor expansion respects the per_node cap."""
    g = GraphStore()
    # Section 16 refers to Section 17; Section 17 has 4 chunks
    for i in range(4):
        g.index_chunk(_chunk(f"s17doc{i}", 0, [], path="Chapter V > Section 17"))
    # Section 16 cross-refs Section 17
    g.index_chunk(_chunk("s16doc", 0, ["Section 17"], path="Chapter V > Section 16"))

    neighbor_ids = g.neighbors(["s16"], hops=1, per_node=2)
    # s16 itself contributes 1 id; s17 contributes ≤2 ids
    assert len([c for c in neighbor_ids if "s17doc" in c]) <= 2


def test_empty_graph_returns_empty():
    g = GraphStore()
    assert g.chunk_ids_for(["s99"]) == []
    assert g.neighbors(["s99"]) == []

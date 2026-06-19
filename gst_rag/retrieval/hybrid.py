"""Hybrid retrieval: dense (semantic) + sparse (exact section/notification IDs)
fused with Reciprocal Rank Fusion. Bitemporal metadata filter applied."""
from __future__ import annotations

from typing import Optional

from ..config import get_settings
from ..embeddings import get_embedder
from ..schema import RetrievalHit
from ..vectorstore import get_store


def _rrf(weighted_lists: list[tuple[list[RetrievalHit], float]], k: int = 60) -> list[RetrievalHit]:
    """Weighted Reciprocal Rank Fusion. Each list contributes weight/(k+rank+1).
    Equal weights (1.0, 1.0) reproduces the old unweighted behaviour exactly."""
    scores: dict[str, float] = {}
    best: dict[str, RetrievalHit] = {}
    for hits, weight in weighted_lists:
        for rank, h in enumerate(hits):
            cid = h.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank + 1)
            best.setdefault(cid, h)
    fused = []
    for cid, sc in scores.items():
        h = best[cid]
        fused.append(RetrievalHit(chunk=h.chunk, score=sc, source="hybrid", origin=h.origin))
    fused.sort(key=lambda x: x.score, reverse=True)
    # backstop dedup, consistent with the ingest-time policy (dedup.cross_doc): by
    # default collapse only an identical passage from the SAME doc (key = doc_id+hash),
    # so cross-doc copies — bare-law Rule 86A and a circular that quotes it — both
    # survive for citation diversity. With cross_doc on, collapse by bare hash too.
    cross_doc = bool(get_settings().p("dedup", "cross_doc", default=False))
    seen: set = set()
    deduped: list[RetrievalHit] = []
    for h in fused:
        ch = h.chunk
        if not ch.content_hash:
            deduped.append(h)
            continue
        key = ch.content_hash if cross_doc else (ch.doc_id, ch.content_hash)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(h)
    return deduped


def hybrid_retrieve(query: str, flt: Optional[dict] = None, top_k: Optional[int] = None,
                    trace: Optional[dict] = None):
    """Dense ⊕ sparse fused with RRF. Pass a `trace` dict to capture the ranked
    candidate lists (dense / sparse / fused / search_text) for the eval harness —
    default None = zero overhead, no behaviour change in the production path."""
    s = get_settings()
    top_k = top_k or s.p("retrieval", "hybrid_top_k", default=60)
    emb = get_embedder()
    store = get_store()

    # HyDE: search on `query + hypothetical passage` (dense AND sparse — the passage
    # names the provision in the law's own words, which is what surfaces the right
    # chunk for a paraphrased query). Cached, so the same text is reused at rerank.
    from .hyde import augment_query

    search_text = augment_query(query)
    dense_vec = emb.encode_dense([search_text])[0]
    sparse_vec = emb.encode_sparse([search_text])[0]
    dense_w = float(s.p("retrieval", "dense_weight", default=1.0))
    sparse_w = float(s.p("retrieval", "sparse_weight", default=1.0))
    dense_hits = store.search_dense(dense_vec, top_k, flt)
    sparse_hits = store.search_sparse(sparse_vec, top_k, flt)
    lists = [(dense_hits, dense_w), (sparse_hits, sparse_w)]
    # SECONDARY reference index (e.g. case-law): query it too and merge at EQUAL weight
    # so reference candidates reach the cross-encoder reranker (a low RRF weight here
    # would push them below the rerank window and silently exclude them for case-only
    # queries). Statute PRIORITY is applied later as a soft post-rerank demotion, not
    # by starving the candidate pool. No-op when QDRANT_PATH_REF is unset.
    if s.p("retrieval", "reference_enabled", default=True):
        from ..vectorstore import get_ref_store

        ref = get_ref_store()
        if ref is not None:
            rd = [h.model_copy(update={"origin": "reference"}) for h in ref.search_dense(dense_vec, top_k, flt)]
            rs = [h.model_copy(update={"origin": "reference"}) for h in ref.search_sparse(sparse_vec, top_k, flt)]
            lists.append((rd, dense_w))
            lists.append((rs, sparse_w))
    fused = _rrf(lists)
    if trace is not None:
        trace["dense"] = dense_hits
        trace["sparse"] = sparse_hits
        trace["fused"] = fused
        trace["search_text"] = search_text
    return fused[:top_k]

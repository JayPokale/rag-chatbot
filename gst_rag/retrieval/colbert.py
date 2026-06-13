"""ColBERT late-interaction rerank tier (compute-on-the-fly).

MaxSim(query, doc) = sum over query tokens of the max cosine similarity to any
doc token. Uses bge-m3's ColBERT vectors, computed per-query for the top
fusion candidates only (no storage). Gated by retrieval.colbert; default off.
Returns the input order unchanged whenever ColBERT is unavailable, so it is a
safe no-op on the fallback path.
"""
from __future__ import annotations

from ..config import get_settings
from ..embeddings import get_embedder
from ..logging_utils import get_logger
from ..schema import RetrievalHit

log = get_logger("colbert")


def enabled() -> bool:
    return bool(get_settings().p("retrieval", "colbert", default=False))


def _maxsim(q: list[list[float]], d: list[list[float]]) -> float:
    """Sum_i max_j (q_i . d_j). bge-m3 ColBERT vectors are L2-normalised, so a
    dot product is cosine. Pure python to avoid a hard numpy dependency here;
    token counts are small (<=512) and we only score a few candidates."""
    if not q or not d:
        return 0.0
    total = 0.0
    for qi in q:
        best = -1.0
        for dj in d:
            s = 0.0
            for a, b in zip(qi, dj):
                s += a * b
            if s > best:
                best = s
        total += best
    return total


def colbert_rerank(query: str, hits: list[RetrievalHit],
                   top_n: int | None = None) -> list[RetrievalHit]:
    """Re-order `hits` by ColBERT MaxSim to `query`. No-op (returns hits
    unchanged, trimmed to top_n) when disabled or ColBERT vectors are absent.
    Sets hit.source='colbert' and hit.score=maxsim for the reordered hits."""
    s = get_settings()
    top_n = top_n or int(s.p("retrieval", "colbert_top_n", default=len(hits)))
    if not enabled() or not hits:
        return hits[:top_n]
    cand = int(s.p("retrieval", "colbert_candidates", default=min(20, len(hits))))
    pool = hits[:cand]
    emb = get_embedder()
    qv = emb.encode_colbert([query])
    dv = emb.encode_colbert([h.chunk.text for h in pool])
    if qv is None or dv is None:
        return hits[:top_n]
    qmat = qv[0]
    rescored = [
        RetrievalHit(chunk=h.chunk, score=_maxsim(qmat, dmat), source="colbert")
        for h, dmat in zip(pool, dv)
    ]
    rescored.sort(key=lambda x: x.score, reverse=True)
    # keep any candidates beyond the scored pool after the reordered ones
    tail = hits[cand:]
    return (rescored + tail)[:top_n]

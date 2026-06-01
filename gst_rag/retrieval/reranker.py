"""Cross-encoder reranker (bge-reranker-v2-m3). High-precision second pass.

Graceful degradation: without the model, keep fusion order (no-op) but trim to N.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..schema import RetrievalHit


@lru_cache
def _model():
    # sentence-transformers CrossEncoder: fast tokenizer, robust across
    # transformers versions (FlagReranker's slow-tokenizer path breaks on 5.x).
    try:
        from sentence_transformers import CrossEncoder  # type: ignore

        return CrossEncoder(get_settings().rerank_model)
    except Exception:
        return None


def rerank(query: str, hits: list[RetrievalHit], top_n: Optional[int] = None) -> list[RetrievalHit]:
    top_n = top_n or get_settings().p("retrieval", "rerank_top_n", default=6)
    if not hits:
        return []
    model = _model()
    if model is None:
        return hits[:top_n]
    pairs = [(query, h.chunk.text) for h in hits]
    scores = model.predict(pairs)
    scores = [float(s) for s in scores]
    rescored = [
        RetrievalHit(chunk=h.chunk, score=float(sc), source="rerank")
        for h, sc in zip(hits, scores)
    ]
    rescored.sort(key=lambda x: x.score, reverse=True)
    return rescored[:top_n]

"""Cross-encoder reranker (bge-reranker-v2-m3). High-precision second pass.

Graceful degradation: without the model, keep fusion order (no-op) but trim to N.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import RetrievalHit

log = get_logger("reranker")

# A query that names a section/rule ("conditions under section 16", "u/s 17(5)")
# should rank the *actual* §16 text above chunks that merely cross-reference it
# (e.g. the §20 ISD clause "...subject to the same conditions as ... section 16").
_SEC_Q = re.compile(r"\b(?:section|sec\.?|u/s)\s*(\d+[A-Z]?)", re.I)
_RULE_Q = re.compile(r"\brule\s*(\d+[A-Z]?)", re.I)


def _query_refs(query: str) -> tuple[set[str], set[str]]:
    secs = {m.group(1).upper() for m in _SEC_Q.finditer(query)}
    rules = {m.group(1).upper() for m in _RULE_Q.finditer(query)}
    return secs, rules


def _matches_ref(chunk, secs: set[str], rules: set[str]) -> bool:
    path = chunk.parent_section_path or ""
    if any(re.search(rf"\bSection {re.escape(n)}\b", path) for n in secs):
        return True
    if any(re.search(rf"\bRule {re.escape(n)}\b", path) for n in rules):
        return True
    return False


@lru_cache
def _model():
    # sentence-transformers CrossEncoder: fast tokenizer, robust across
    # transformers versions (FlagReranker's slow-tokenizer path breaks on 5.x).
    # Default to CPU: on a small GPU the bge-m3 embedder already holds most VRAM,
    # so loading this 568M cross-encoder on CUDA risks OOM. CPU cross-encode is the
    # dominant query latency, so keep max_length short — legal chunks are short
    # (<=480 tok) and the first ~256 tokens decide relevance; 512->256 ~halves it.
    # Override device with RERANK_DEVICE=cuda, length with RERANK_MAX_LENGTH.
    import os

    try:
        from sentence_transformers import CrossEncoder  # type: ignore
    except Exception as e:
        log.warning("reranker unavailable (sentence-transformers import failed: %s); "
                    "using fusion order only", e)
        return None
    model_name = get_settings().rerank_model
    maxlen = int(os.getenv("RERANK_MAX_LENGTH", "256"))
    device = os.getenv("RERANK_DEVICE", "cpu")
    # Try the configured device, then fall back to CPU. A silent None here (the old
    # behavior) collapses the pipeline to raw fusion order with NO section boost — the
    # quality cliff that hid behind a bare `except`. On this 5.6GB GPU a second process
    # (ingest / a parallel query) can exhaust VRAM and CUDA-OOM the load; CPU still works.
    for dev in [device] + (["cpu"] if device != "cpu" else []):
        try:
            return CrossEncoder(model_name, device=dev, max_length=maxlen)
        except Exception as e:
            log.warning("reranker load on %s failed (%s)%s", dev, e,
                        "; retrying on cpu" if dev != "cpu" else "; fusion order only")
    return None


def rerank(query: str, hits: list[RetrievalHit], top_n: Optional[int] = None) -> list[RetrievalHit]:
    s = get_settings()
    top_n = top_n or s.p("retrieval", "rerank_top_n", default=6)
    if not hits:
        return []
    model = _model()
    if model is None:
        return hits[:top_n]
    # Scoring every fusion candidate with a 568M cross-encoder is the main query
    # latency (esp. on CPU). The RRF fusion already orders well, so only rerank the
    # strongest `rerank_candidates` — the rest never make top_n anyway. 12 keeps the
    # top_n=6 cut well-supplied while cutting CPU rerank time vs the old 16.
    cand = int(os.getenv("RERANK_CANDIDATES", str(s.p("retrieval", "rerank_candidates", default=12))))
    pool = hits[:cand]
    pairs = [(query, h.chunk.text) for h in pool]
    scores = model.predict(pairs)
    rescored = [
        RetrievalHit(chunk=h.chunk, score=float(sc), source="rerank")
        for h, sc in zip(pool, scores)
    ]
    # Section/rule-aware boost: if the query cites a section, lift chunks whose
    # breadcrumb path is that exact section by one score tier (the full candidate
    # spread), so the cited provision out-ranks chunks that only reference it. Done
    # before the top_n trim so a strong match buried mid-pool still surfaces.
    secs, rules = _query_refs(query)
    if (secs or rules) and rescored:
        vals = [h.score for h in rescored]
        spread = (max(vals) - min(vals)) or 1.0
        for h in rescored:
            if _matches_ref(h.chunk, secs, rules):
                h.score += spread
    rescored.sort(key=lambda x: x.score, reverse=True)
    return rescored[:top_n]

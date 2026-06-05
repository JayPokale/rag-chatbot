"""Semantic (late) chunking — split prose at meaning boundaries.

Structural splitting needs anchors (Section/Rule/heading). Unstructured prose with
none — an instruction's flowing explanation, an FAQ answer — gets cut at arbitrary
sentence windows that slice a single idea in half.

This splits where *meaning* shifts: embed each sentence with bge-m3, then cut where
the running topic vector and the next sentence diverge (cosine below a threshold),
respecting the token budget. Adjacent sentences about the same point stay together;
a topic change starts a new chunk.

Only used in the no-anchor fallback when the real embedder is available; otherwise
the caller uses the sentence-window split.
"""
from __future__ import annotations

import os
import re
from typing import Iterable

from ..logging_utils import get_logger
from .tokenize import count_tokens

log = get_logger("semantic")

_SENT = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z(0-9])")


def _sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT.split(text) if p.strip()]
    return parts


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def semantic_split(text: str, max_tokens: int) -> list[str]:
    """Yield meaning-coherent chunks. Falls back to one chunk if too short."""
    sents = _sentences(text)
    if len(sents) < 4:
        return [text.strip()] if text.strip() else []

    from ..embeddings import get_embedder

    emb = get_embedder()
    if not emb.is_real:
        return _window(sents, max_tokens)

    threshold = float(os.getenv("SEMANTIC_THRESHOLD", "0.55"))
    vecs = emb.encode_dense(sents)

    chunks: list[str] = []
    cur: list[str] = [sents[0]]
    cur_vec = vecs[0]
    cur_tok = count_tokens(sents[0])
    for i in range(1, len(sents)):
        sim = _cos(cur_vec, vecs[i])
        nxt_tok = count_tokens(sents[i])
        # cut on a topic shift OR when the budget would overflow
        if (sim < threshold or cur_tok + nxt_tok > max_tokens) and cur:
            chunks.append(" ".join(cur))
            cur = [sents[i]]
            cur_vec = vecs[i]
            cur_tok = nxt_tok
        else:
            cur.append(sents[i])
            # running centroid keeps the comparison stable across the chunk
            n = len(cur)
            cur_vec = [(cur_vec[j] * (n - 1) + vecs[i][j]) / n for j in range(len(cur_vec))]
            cur_tok += nxt_tok
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _window(sents: list[str], max_tokens: int) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    tok = 0
    for s in sents:
        st = count_tokens(s)
        if buf and tok + st > max_tokens:
            out.append(" ".join(buf))
            buf = [buf[-1]] if buf else []   # 1-sentence overlap
            tok = count_tokens(buf[0]) if buf else 0
        buf.append(s)
        tok += st
    if buf:
        out.append(" ".join(buf))
    return out

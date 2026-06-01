"""bge-m3 embedder: dense + sparse in one model (free hybrid).

Graceful degradation: if FlagEmbedding/torch absent, fall back to a deterministic
hash embedding so the pipeline, ingestion, and tests still run anywhere.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("embedder")
_DIM = 1024


class Embedder:
    def __init__(self, model: Optional[str] = None):
        self.model_name = model or get_settings().embed_model
        self._model = None
        self._real = False
        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore

            self._model = BGEM3FlagModel(self.model_name, use_fp16=True)
            self._real = True
            log.info("loaded real embedder %s", self.model_name)
        except Exception as e:  # pragma: no cover - depends on env
            log.warning("embedder fallback (hash) — %s not available: %s", self.model_name, e)

    # --- public ---
    def encode_dense(self, texts: list[str]) -> list[list[float]]:
        if self._real:
            out = self._model.encode(texts, return_dense=True, return_sparse=False)
            return [v.tolist() for v in out["dense_vecs"]]
        return [self._hash_vec(t) for t in texts]

    def encode_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        """Lexical sparse weights (term-id -> weight) for hybrid search."""
        if self._real:
            out = self._model.encode(texts, return_dense=False, return_sparse=True)
            return [
                {int(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]
            ]
        return [self._hash_sparse(t) for t in texts]

    def encode(self, texts: list[str]) -> tuple[list[list[float]], list[dict[int, float]]]:
        if self._real:
            out = self._model.encode(texts, return_dense=True, return_sparse=True)
            dense = [v.tolist() for v in out["dense_vecs"]]
            sparse = [{int(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]]
            return dense, sparse
        return [self._hash_vec(t) for t in texts], [self._hash_sparse(t) for t in texts]

    @property
    def is_real(self) -> bool:
        return self._real

    # --- deterministic fallback (NOT for production retrieval quality) ---
    def _hash_vec(self, text: str) -> list[float]:
        vec = [0.0] * _DIM
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % _DIM] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def _hash_sparse(self, text: str) -> dict[int, float]:
        d: dict[int, float] = {}
        for tok in text.lower().split():
            tid = int(hashlib.md5(tok.encode()).hexdigest(), 16) % 100000
            d[tid] = d.get(tid, 0.0) + 1.0
        return d


@lru_cache
def get_embedder() -> Embedder:
    return Embedder()

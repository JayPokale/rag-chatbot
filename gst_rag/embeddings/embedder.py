"""bge-m3 embedder: dense + sparse in one model (free hybrid).

Graceful degradation: if FlagEmbedding/torch absent, fall back to a deterministic
hash embedding so the pipeline, ingestion, and tests still run anywhere.
"""
from __future__ import annotations

import hashlib
import threading
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger

_ENCODE_LOCK = threading.Lock()

log = get_logger("embedder")
_DIM = 1024


class Embedder:
    def __init__(self, model: Optional[str] = None):
        self.model_name = model or get_settings().embed_model
        self._model = None
        self._real = False
        # Throughput/VRAM controls. Defaults tuned for a 6 GB GPU (1660 Ti) with no
        # tensor cores: small batch + short max_length avoids OOM/thrash from the
        # 8192-token default padding. Legal chunks are short, so 512 loses nothing.
        import os

        self._batch = int(os.getenv("EMBED_BATCH_SIZE", "8"))
        self._maxlen = int(os.getenv("EMBED_MAX_LENGTH", "512"))
        # expandable_segments cuts CUDA fragmentation OOM on small GPUs, but on some
        # driver/toolkit combos its VMM path (cuMemCreate/cuMemAddressReserve) throws
        # "CUDA driver error: out of memory" at the FIRST allocation — even on an
        # empty 80 GB A100 (IITH slurm A100s, 2026-07-25: a raw torch.zeros(device=
        # 'cuda') worked, but bge-m3 with this flag OOM'd on an idle card). So it is
        # OPT-IN now, not forced: set EMBED_EXPANDABLE_SEGMENTS=1 to re-enable it on a
        # fragmentation-prone small GPU.
        if os.getenv("EMBED_EXPANDABLE_SEGMENTS", "").strip().lower() in ("1", "true", "yes"):
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # Pin to ONE device. Left unset, BGEM3FlagModel fans encode out over a
        # multiprocessing pool that forks a full model copy per worker — on a 6 GB
        # card that stacks ~5× fp16 bge-m3 (~5.6 GB) and OOMs every query. EMBED_DEVICE
        # overrides ("cuda:0" | "cpu"); default = single GPU if present, else CPU.
        device = os.getenv("EMBED_DEVICE", "").strip()
        if not device:
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        # CPU is ALWAYS the fallback before the hash stub (owner rule): a full GPU
        # (e.g. a co-tenant LLM holding 89 GB of the H100) must degrade to a REAL
        # model on CPU, never to garbage hash vectors.
        for dev in [device] + (["cpu"] if device != "cpu" else []):
            use_fp16 = dev != "cpu"    # fp16 on CPU is unsupported/slow
            try:
                from FlagEmbedding import BGEM3FlagModel  # type: ignore

                self._model = BGEM3FlagModel(self.model_name, use_fp16=use_fp16, devices=dev)
                self._real = True
                log.info(
                    "loaded real embedder %s (device=%s, fp16=%s, batch=%d, max_length=%d)",
                    self.model_name, dev, use_fp16, self._batch, self._maxlen,
                )
                break
            except Exception as e:  # pragma: no cover - depends on env
                log.warning("embedder load failed on %s: %s%s", dev, e,
                            "; retrying on cpu" if dev != "cpu" else "")
        if not self._real:  # pragma: no cover - depends on env
            log.warning("embedder fallback (hash) — %s not available on any device", self.model_name)

    # --- internal ---
    def _model_encode(self, texts: list[str], **kwargs):
        """self._model.encode with a one-time CUDA -> CPU degrade. FlagEmbedding
        moves the model onto the GPU at the FIRST encode (not at load), so a full
        card or a broken CUDA context surfaces HERE, past the load-time fallback.
        Catch it, reload bge-m3 on CPU, and retry — a REAL model on CPU beats
        crashing the whole ingest (owner rule: never fall through to hash vectors)."""
        try:
            return self._model.encode(
                texts, batch_size=self._batch, max_length=self._maxlen, **kwargs)
        except RuntimeError as e:
            if "cuda" not in str(e).lower() and "cudnn" not in str(e).lower():
                raise
            log.warning("CUDA encode failed (%s) — reloading embedder on CPU and retrying", e)
            from FlagEmbedding import BGEM3FlagModel  # type: ignore
            self._model = BGEM3FlagModel(self.model_name, use_fp16=False, devices="cpu")
            return self._model.encode(
                texts, batch_size=self._batch, max_length=self._maxlen, **kwargs)

    # --- public ---
    def encode_dense(self, texts: list[str]) -> list[list[float]]:
        if self._real:
            with _ENCODE_LOCK:
                out = self._model_encode(texts, return_dense=True, return_sparse=False)
            return [v.tolist() for v in out["dense_vecs"]]
        return [self._hash_vec(t) for t in texts]

    def encode_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        """Lexical sparse weights (term-id -> weight) for hybrid search."""
        if self._real:
            with _ENCODE_LOCK:
                out = self._model_encode(texts, return_dense=False, return_sparse=True)
            return [
                {int(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]
            ]
        return [self._hash_sparse(t) for t in texts]

    def encode_colbert(self, texts: list[str]) -> list[list[list[float]]] | None:
        """Token-level ColBERT multi-vectors for late-interaction rerank.
        Returns one [n_tokens, dim] matrix per text, or None when the real model
        is absent (callers must treat None as 'skip ColBERT')."""
        if not self._real:
            return None
        try:
            with _ENCODE_LOCK:
                out = self._model.encode(
                    texts, return_dense=False, return_sparse=False,
                    return_colbert_vecs=True,
                    batch_size=self._batch, max_length=self._maxlen,
                )
            vecs = out["colbert_vecs"]
            return [[row.tolist() for row in mat] for mat in vecs]
        except Exception as e:  # never break retrieval on ColBERT failure
            log.warning("colbert encode failed (%s); skipping ColBERT tier", e)
            return None

    def encode(self, texts: list[str]) -> tuple[list[list[float]], list[dict[int, float]]]:
        if self._real:
            with _ENCODE_LOCK:
                out = self._model_encode(texts, return_dense=True, return_sparse=True)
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

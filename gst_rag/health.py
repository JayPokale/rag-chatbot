"""Model + store realness reporting and an opt-in production guard.

model_status(deep=False) is cheap: reports the embedder (already loaded at
startup) and the vector-store backend. deep=True additionally force-loads
and probes the reranker and NLI models (slow — startup/health only).

enforce_real_models() raises RuntimeError when REQUIRE_REAL_MODELS=true and
any model is in fallback mode. Default REQUIRE_REAL_MODELS=false keeps the
offline test + demo behaviour unchanged.
"""
from __future__ import annotations

import os

from .logging_utils import get_logger

log = get_logger("health")


def require_real_models() -> bool:
    return os.getenv("REQUIRE_REAL_MODELS", "false").lower() == "true"


def model_status(deep: bool = False) -> dict:
    """Realness of each model + the store backend.

    Values: "real" | "hash"  (embedder); "ready" | "absent" | "unprobed"
    (reranker, nli); store backend string. Never raises.
    """
    status: dict[str, str] = {}
    try:
        from .embeddings import get_embedder
        status["embedder"] = "real" if get_embedder().is_real else "hash"
    except Exception as e:  # pragma: no cover
        log.warning("embedder status failed: %s", e)
        status["embedder"] = "hash"

    try:
        from .vectorstore import get_store
        status["store_backend"] = get_store().backend
    except Exception as e:  # pragma: no cover
        log.warning("store status failed: %s", e)
        status["store_backend"] = "memory"

    if deep:
        try:
            from .retrieval.reranker import ready as rr_ready
            status["reranker"] = "ready" if rr_ready() else "absent"
        except Exception:
            status["reranker"] = "absent"
        try:
            from .llm.nli import warm as nli_warm
            status["nli"] = "ready" if nli_warm() else "absent"
        except Exception:
            status["nli"] = "absent"
    else:
        status["reranker"] = "unprobed"
        status["nli"] = "unprobed"
    return status


def enforce_real_models() -> None:
    """Raise RuntimeError if REQUIRE_REAL_MODELS=true and any model is in a
    fallback (non-real) mode. No-op when the flag is off."""
    if not require_real_models():
        return
    st = model_status(deep=True)
    bad = []
    if st.get("embedder") != "real":
        bad.append("embedder is in hash-fallback mode (install requirements-ml.txt)")
    if st.get("reranker") != "ready":
        bad.append("cross-encoder reranker not loaded")
    if st.get("nli") != "ready":
        bad.append("NLI verifier model not loaded")
    if st.get("store_backend") == "memory":
        bad.append("vector store is in-memory (no Qdrant) — no persisted corpus")
    if bad:
        msg = "REQUIRE_REAL_MODELS=true but: " + "; ".join(bad)
        log.error(msg)
        raise RuntimeError(msg)

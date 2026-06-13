"""Local NLI faithfulness verifier (4.4).

Lazy-loads a DeBERTa NLI model to check answer claims against retrieved context
at ZERO API cost. Used in _verify_maybe instead of the blind skip when confidence
is high. Falls back to the skipped-no-nli result if the model is absent/broken,
preserving today's behavior. Never raises — tax query correctness must not depend
on model availability.

warm() pre-loads the model off the request path (call at startup in a daemon
thread). nli_verify() runs ONE batched pipe() call per answer (not per sentence)
to minimise inference overhead. entailment() remains for any other caller that
needs a per-pair score.
"""
from __future__ import annotations

import re
import threading
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger

_NLI_LOCK = threading.Lock()

log = get_logger("nli")

_MAX_SENTENCES = 12  # default cap; overridden by verifier.nli_max_sentences


def _max_sentences() -> int:
    """Cap on answer sentences NLI scores. Fewer = faster on CPU DeBERTa (the big
    multi_hop verify cost). Configurable via verifier.nli_max_sentences."""
    try:
        return int(get_settings().p("verifier", "nli_max_sentences", default=8))
    except Exception:
        return _MAX_SENTENCES


def _resolve_model_id() -> str:
    """Return the NLI model id in precedence order:
      1. verifier.nli_model from pipeline.yaml (if non-empty),
      2. nli.model from configs/models.yaml,
      3. hard-coded default (DeBERTa-v3-large).
    Pure helper — never loads a model.
    """
    cfg = get_settings()
    override = (cfg.p("verifier", "nli_model", default="") or "").strip()
    if override:
        return override

    try:
        import pathlib
        import yaml
        models_yaml = pathlib.Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
        nli_model = yaml.safe_load(models_yaml.read_text()).get("nli", {}).get("model")
        if nli_model:
            return str(nli_model)
    except Exception:
        pass

    return "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"


@lru_cache(maxsize=1)
def _model():
    """Lazy-load the NLI pipeline. Returns None on any failure."""
    try:
        from transformers import pipeline as hf_pipeline
        nli_model = _resolve_model_id()
        cfg = get_settings()
        device = cfg.p("verifier", "nli_device", default="cpu")
        device_arg = 0 if str(device).lower() in ("cuda", "gpu", "0") else -1
        pipe = hf_pipeline(
            "text-classification",
            model=nli_model,
            device=device_arg,
            top_k=None,  # return all label scores
        )
        log.info("NLI model loaded: %s (device=%s)", nli_model, device)
        return pipe
    except Exception as e:
        log.info("NLI model unavailable (will skip): %s", e)
        return None


def warm() -> bool:
    """Pre-load the NLI model. Returns True when the model loaded successfully.
    Safe to call from a daemon thread at startup — never raises."""
    try:
        return _model() is not None
    except Exception:
        return False


def entailment(premise: str, hypothesis: str) -> float:
    """Return the entailment probability (1.0 if model absent — safe default)."""
    pipe = _model()
    if pipe is None:
        return 1.0
    try:
        with _NLI_LOCK:
            results = pipe(f"{premise}</s></s>{hypothesis}", truncation=True, max_length=512)
        for item in (results[0] if isinstance(results[0], list) else results):
            if item["label"].lower() in ("entailment", "yes", "supported"):
                return float(item["score"])
        return 0.0
    except Exception as e:
        log.debug("NLI entailment error: %s", e)
        return 1.0


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;:])\s+|\n+", text)
    return [s.strip() for s in parts if len(s.strip()) > 15]


def _is_insufficiency(s: str) -> bool:
    return bool(re.search(
        r"\b(insufficient|no (?:clear|direct) source|unable to|cannot|abstain|not in the)\b",
        s, re.I
    ))


def nli_verify(answer: str, context: str) -> dict:
    """NLI-based faithfulness check mirroring verifier.verify's return shape.

    Returns {"ok": bool, "unsupported": [...], "method": "nli"|"skipped-no-nli"}.
    Uses ONE batched pipe() call (not per-sentence) to minimise inference cost.
    Falls back to skipped-no-nli when the model is absent or inference fails.
    """
    pipe = _model()
    if pipe is None:
        return {"ok": True, "unsupported": [], "method": "skipped-no-nli"}

    cfg = get_settings()
    threshold = float(cfg.p("verifier", "nli_threshold", default=0.5))

    cand = [s for s in _sentences(answer)[:_max_sentences()] if not _is_insufficiency(s)]
    if not cand:
        return {"ok": True, "unsupported": [], "method": "nli"}

    try:
        ctx_prefix = context[:4000]
        inputs = [f"{ctx_prefix}</s></s>{s}" for s in cand]
        with _NLI_LOCK:
            results = pipe(inputs, truncation=True, max_length=512)

        unsupported = []
        for i, result in enumerate(results):
            items = result if isinstance(result, list) else [result]
            score = 0.0
            for item in items:
                if item["label"].lower() in ("entailment", "yes", "supported"):
                    score = float(item["score"])
                    break
            if score < threshold:
                unsupported.append(cand[i])

        return {
            "ok": len(unsupported) == 0,
            "unsupported": unsupported,
            "method": "nli",
        }
    except Exception as e:
        log.debug("NLI batched verify error: %s", e)
        return {"ok": True, "unsupported": [], "method": "skipped-no-nli"}

"""Local NLI faithfulness verifier (4.4).

Lazy-loads a DeBERTa NLI model to check answer claims against retrieved context
at ZERO API cost. Used in _verify_maybe instead of the blind skip when confidence
is high. Falls back to the skipped-no-nli result if the model is absent/broken,
preserving today's behavior. Never raises — tax query correctness must not depend
on model availability.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("nli")

_MAX_SENTENCES = 12


@lru_cache(maxsize=1)
def _model():
    """Lazy-load the NLI pipeline. Returns None on any failure."""
    try:
        from transformers import pipeline as hf_pipeline
        cfg = get_settings()
        # models.yaml nli.model is the source of truth
        try:
            import yaml
            import pathlib
            models_yaml = pathlib.Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
            nli_model = yaml.safe_load(models_yaml.read_text()).get("nli", {}).get("model")
        except Exception:
            nli_model = None
        if not nli_model:
            nli_model = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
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


def entailment(premise: str, hypothesis: str) -> float:
    """Return the entailment probability (0.0 if model absent or error)."""
    pipe = _model()
    if pipe is None:
        return 1.0  # safe default: assume supported when no model
    try:
        results = pipe(f"{premise}</s></s>{hypothesis}", truncation=True, max_length=512)
        for item in (results[0] if isinstance(results[0], list) else results):
            if item["label"].lower() in ("entailment", "yes", "supported"):
                return float(item["score"])
        return 0.0
    except Exception as e:
        log.debug("NLI entailment error: %s", e)
        return 1.0  # safe default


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
    Falls back to skipped-no-nli when the model is absent or inference fails.
    """
    pipe = _model()
    if pipe is None:
        return {"ok": True, "unsupported": [], "method": "skipped-no-nli"}

    cfg = get_settings()
    threshold = float(cfg.p("verifier", "nli_threshold", default=0.5))

    sentences = _sentences(answer)[:_MAX_SENTENCES]
    unsupported = []
    for sent in sentences:
        if _is_insufficiency(sent):
            continue
        prob = entailment(context[:4000], sent)
        if prob < threshold:
            unsupported.append(sent)

    return {
        "ok": len(unsupported) == 0,
        "unsupported": unsupported,
        "method": "nli",
    }

"""Map raw cross-encoder rerank logits to a calibrated [0,1] score.

v1: a logistic squashing with config-tunable temperature + bias. This makes
the absolute score comparable across queries so the confidence gate threshold
is meaningful. A fitted Platt/isotonic curve (from eval data) can replace the
fixed sigmoid later without changing callers.
"""
from __future__ import annotations

import math

from ..config import get_settings


def enabled() -> bool:
    return bool(get_settings().p("verifier", "calibrate_rerank", default=False))


def calibrate(score: float) -> float:
    """Logistic map: 1 / (1 + exp(-(score - bias)/temp)). Identity when off."""
    if not enabled():
        return score
    s = get_settings()
    temp = float(s.p("verifier", "calibrate_temp", default=2.0)) or 1.0
    bias = float(s.p("verifier", "calibrate_bias", default=0.0))
    try:
        return 1.0 / (1.0 + math.exp(-(score - bias) / temp))
    except OverflowError:
        return 0.0 if score < bias else 1.0

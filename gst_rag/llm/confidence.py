"""Confidence gate. Tax law: a wrong answer is worse than no answer."""
from __future__ import annotations

from ..config import get_settings
from ..schema import RetrievalHit


def score_confidence(hits: list[RetrievalHit]) -> float:
    """Blend top score + spread + coverage into a 0..1 confidence.

    Two regimes so the gate is scale-invariant:
    - Calibrated scorer (cross-encoder rerank / cosine, top in [0.05, 1]): trust the
      absolute score — the production path. Formula unchanged.
    - Uncalibrated scorer (raw RRF fusion values ~0.016 when no rerank model is
      loaded): absolute magnitude is meaningless, so score on scale-invariant
      SEPARATION of the top hit from the field instead. Without this, every
      offline query collapses to ~0 confidence and always abstains.
    """
    if not hits:
        return 0.0
    scores = [float(h.score) for h in hits]
    top = scores[0]
    coverage = min(len(hits) / 4.0, 1.0)

    if 0.05 <= top <= 1.0:
        spread = (top - scores[1]) if len(scores) > 1 else top
        return round(0.6 * top + 0.25 * min(spread, 1.0) + 0.15 * coverage, 3)

    # uncalibrated: how far does the top hit stand out from the rest (0..1)?
    if len(scores) > 1:
        rng = max(scores) - min(scores)
        mean_rest = sum(scores[1:]) / len(scores[1:])
        separation = (top - mean_rest) / rng if rng > 1e-9 else 0.0
    else:
        separation = 1.0
    separation = max(0.0, min(separation, 1.0))
    return round(0.6 * separation + 0.4 * coverage, 3)


def should_abstain(confidence: float) -> bool:
    return confidence < get_settings().confidence_threshold

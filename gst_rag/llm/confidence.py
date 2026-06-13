"""Confidence gate. Tax law: a wrong answer is worse than no answer."""
from __future__ import annotations

from typing import Optional

from ..config import get_settings
from ..schema import RetrievalHit


def score_confidence(hits: list[RetrievalHit], reranked: Optional[bool] = None) -> float:
    """Blend top score + spread + coverage into a 0..1 confidence.

    Two regimes so the gate is scale-invariant:
    - ABSOLUTE (a real cross-encoder reranked the hits): trust the absolute score —
      a low rerank score means genuinely weak relevance and SHOULD pull confidence
      down (→ abstain). This is the production path.
    - SEPARATION (no reranker; hits carry raw RRF fusion values ~0.016): absolute
      magnitude is meaningless, so score on how far the top hit stands out from the
      field instead. Without this, every offline query collapses to ~0 and abstains.

    `reranked` selects the regime explicitly and is the caller's source of truth:
      True  -> always absolute (production, reranker loaded);
      False -> always separation (offline / no reranker).
    When None (the default, used by unit tests), the regime is inferred from the top
    score magnitude (legacy behaviour: a top in [0.05, 1] looks calibrated).

    Passing `reranked` explicitly is what removes the old flap: HyDE non-determinism
    used to nudge the top rerank score across the 0.05 boundary and swing confidence
    between ~0.4 (absolute) and ~0.99 (separation, falsely confident on weak hits)
    for the SAME query. With the regime fixed by the caller, the same query scores
    the same way every run.
    """
    if not hits:
        return 0.0
    scores = [float(h.score) for h in hits]
    top = scores[0]
    coverage = min(len(hits) / 4.0, 1.0)

    if reranked is None:
        use_absolute = 0.05 <= top <= 1.0
    else:
        use_absolute = reranked

    if use_absolute:
        t = max(0.0, min(top, 1.0))
        spread = (t - max(0.0, min(scores[1], 1.0))) if len(scores) > 1 else t
        return round(0.6 * t + 0.25 * min(max(spread, 0.0), 1.0) + 0.15 * coverage, 3)

    # separation: how far does the top hit stand out from the rest (0..1)?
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

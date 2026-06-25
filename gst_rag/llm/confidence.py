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


def reference_dominated(hits: list[RetrievalHit]) -> bool:
    """True when the best evidence is case-law (the secondary reference index leads the
    result). Case headnote prose scores systematically lower on the cross-encoder than
    statute text that quotes the query verbatim, so a reference-led answer needs a lower
    abstain floor — otherwise valid rulings are gated out as 'insufficient source'. The
    TOP hit's origin decides, since that's what leads the answer."""
    return bool(hits) and getattr(hits[0], "origin", "primary") == "reference"


def names_top_provision(hits: list[RetrievalHit], sections, rules) -> bool:
    """True when the query NAMED a section/rule (explicitly or via concept-anchoring) and the
    top hit is the EXACT match for it. That's a high-precision signal: the cross-encoder's
    absolute score can be modest for terse statutory clauses (e.g. §9(5) ≈ §9(4)), dragging
    confidence under the gate even though we retrieved exactly the asked-for provision. The
    caller uses this to floor confidence so a correct named-provision hit isn't discarded to
    the (possibly wrong) general fallback."""
    if not hits or not (sections or rules):
        return False
    from ..retrieval.reranker import _ref_level
    return _ref_level(hits[0].chunk, set(sections), set(rules)) == 2


def should_abstain(confidence: float, *, reference_dominated: bool = False) -> bool:
    """Abstain when confidence is below the gate. Statute answers use the strict default
    threshold; a case-law-led answer (reference_dominated) uses the lower
    `confidence.reference_threshold` because case prose scores lower by nature — these are
    clearly-labelled supplementary citations, still grounded in a retrieved ruling and
    still verified downstream, so a lower bar is acceptable for the reference layer."""
    s = get_settings()
    thr = s.confidence_threshold
    if reference_dominated:
        thr = float(s.p("confidence", "reference_threshold", default=thr))
    return confidence < thr

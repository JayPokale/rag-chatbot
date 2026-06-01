"""Debate escalation tier (defend / oppose / judge).

NOT default. Triggered only for ambiguous / conflicting / high-value queries.
Costs ~3x; reserved for the ~5% of traffic where interpretation genuinely differs.
"""
from __future__ import annotations

from .client import get_llm
from .prompts import DEFENDER, JUDGE, OPPONENT


def debate(question: str, context: str, proposed: str) -> str:
    llm = get_llm()
    if not llm.is_real:
        return proposed  # no point debating with a stub
    defense = llm.complete(
        DEFENDER.format(q=question, ctx=context, ans=proposed), model="primary", max_tokens=600
    )
    opposition = llm.complete(
        OPPONENT.format(q=question, ctx=context, ans=proposed), model="primary", max_tokens=600
    )
    ruling = llm.complete(
        JUDGE.format(q=question, ctx=context, defense=defense, opposition=opposition),
        model="primary",
        max_tokens=900,
    )
    return ruling


def needs_debate(query: str, confidence: float, context: str) -> bool:
    """Heuristic trigger: conflicting cues or borderline confidence on a substantive Q."""
    q = query.lower()
    conflict = any(w in q for w in ("conflict", "versus", "whether", "ambiguous", "dispute"))
    borderline = 0.45 <= confidence < 0.6
    return conflict or borderline

"""Decompose multi-hop legal questions into retrievable sub-queries.

Uses the small LLM when available; otherwise a deterministic heuristic split on
conjunctions/conditions so the rest of the pipeline still gets useful sub-queries.
"""
from __future__ import annotations

import re

from ..llm.client import get_llm
from .understanding import QueryAnalysis

_DECOMP_PROMPT = (
    "You are a GST query planner. Break the user question into 2-4 atomic, "
    "self-contained sub-questions that each map to a single statutory provision. "
    "Return one sub-question per line, no numbering.\n\nQuestion: {q}"
)


def decompose(qa: QueryAnalysis) -> list[str]:
    if not qa.multi_hop:
        return [qa.normalized]
    llm = get_llm()
    if llm.is_real:
        out = llm.complete(_DECOMP_PROMPT.format(q=qa.raw), model="small", max_tokens=300)
        subs = [l.strip("-• ").strip() for l in out.splitlines() if l.strip()]
        if subs:
            return subs[:4]
    # heuristic fallback: split on conditional connectors
    parts = re.split(r"\b(?:if|when|used for|provided that|except|unless)\b", qa.raw, flags=re.I)
    parts = [p.strip(" ,.?") for p in parts if len(p.strip()) > 8]
    return parts or [qa.normalized]

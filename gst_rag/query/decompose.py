"""Decompose multi-hop legal questions into retrievable sub-queries.

Uses the small LLM when available; otherwise a deterministic heuristic split on
conjunctions/conditions so the rest of the pipeline still gets useful sub-queries.
"""
from __future__ import annotations

import re

from ..llm.client import get_llm
from .router import is_multi_hop
from .understanding import QueryAnalysis

_DECOMP_PROMPT = (
    "You are a GST query planner. Break the user question into 2-4 atomic, "
    "self-contained sub-questions that each map to a single statutory provision. "
    "Return one sub-question per line, no numbering.\n\nQuestion: {q}"
)


def decompose(qa: QueryAnalysis) -> list[str]:
    # gate on the router's full multi_hop decision (>=2 provisions / relational cue),
    # not the weaker understanding.multi_hop flag — else a "how does §16 relate to
    # Rule 42 and §17" query (no if/when cue) is never decomposed.
    if not is_multi_hop(qa):
        return [qa.normalized]
    # Deterministic per-provision split FIRST (no LLM, throttle-proof): when the query
    # names >=2 provisions, make each one its own sub-query so hybrid retrieval + the
    # reranker's section boost surface that exact provision, then the pipeline unions
    # the chunks. This is what makes multi_hop actually answer "how does §16 relate to
    # Rule 42 and §17" when the free LLM is throttled and the planner would stub.
    provs = [f"section {s}" for s in dict.fromkeys(qa.sections)]
    provs += [f"rule {r}" for r in dict.fromkeys(qa.rules)]
    provs += [f"notification {n}" for n in dict.fromkeys(qa.notifications)]
    if len(provs) >= 2:
        return ([qa.normalized] + provs)[:5]
    # single/zero explicit provision (relational-cue multi_hop): LLM planner, else
    # split on conditional connectors.
    llm = get_llm()
    if llm.is_real:
        try:
            out = llm.complete(_DECOMP_PROMPT.format(q=qa.raw), model="small", max_tokens=300)
        except Exception:
            out = ""
        if out and not out.lstrip().startswith("[STUB"):
            subs = [l.strip("-• ").strip() for l in out.splitlines() if l.strip()]
            if subs:
                return subs[:4]
    parts = re.split(r"\b(?:if|when|used for|provided that|except|unless)\b", qa.raw, flags=re.I)
    parts = [p.strip(" ,.?") for p in parts if len(p.strip()) > 8]
    return parts or [qa.normalized]

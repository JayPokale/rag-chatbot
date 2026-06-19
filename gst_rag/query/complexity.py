"""Complexity gate (v2 adaptive-compute dispatcher). Deterministic, zero-LLM.

Scores a query's reasoning load so the pipeline spends the expensive hierarchical
controller loop ONLY where it pays: simple queries take the fast single-pass; complex
ones (multi-provision, conditional, cross-reference, multi-intent) escalate to the
controller. The gate never calls an LLM, so it is reliable even when the LLM is
throttled — only the controller it escalates to needs the model.
"""
from __future__ import annotations

import re

from .router import _distinct_provisions

# conditional / exception logic -> reasoning over conditions
_CONDITIONAL = re.compile(
    r"\b(if|when|unless|provided\s+that|except|only\s+if|in\s+case|subject\s+to)\b", re.I)
# the query asks how provisions relate -> cross-reference reasoning
_RELATIONAL = re.compile(
    r"\b(interaction|interplay|read\s+with|along\s+with|together\s+with|versus|vs\.?|"
    r"relationship|relate[sd]?|difference\s+between|compared?\s+(?:to|with)|interact[s]?)\b", re.I)
# multiple asks bundled into one message
_MULTI_INTENT = re.compile(
    r"\b(and\s+also|as\s+well\s+as|in\s+addition|furthermore|moreover)\b|;", re.I)
# temporal comparison ("changed since", "evolution")
_TEMPORAL = re.compile(
    r"\b(chang(?:e|ed|es)|since|over\s+the\s+years|evolution|amend(?:ed|ment)|up\s*to\s+date)\b", re.I)
# a numeric-calc cue co-occurring with interpretation -> mixed-tool
_CALC = re.compile(r"\b(calculate|compute|interest|late\s*fee|how\s+much|amount)\b", re.I)


def complexity_signals(qa) -> list[str]:
    """The complexity signals present in `qa` (deterministic, from text + parsed refs)."""
    q = qa.raw or ""
    sigs: list[str] = []
    if len(_distinct_provisions(qa)) >= 2:
        sigs.append("multi_provision")
    if getattr(qa, "multi_hop", False):
        sigs.append("multi_hop_flag")
    if _CONDITIONAL.search(q):
        sigs.append("conditional")
    if _RELATIONAL.search(q):
        sigs.append("relational")
    if _MULTI_INTENT.search(q):
        sigs.append("multi_intent")
    if _TEMPORAL.search(q):
        sigs.append("temporal")
    if q.count("?") > 1:
        sigs.append("multi_question")
    if len(q.split()) >= 28:
        sigs.append("long")
    # mixed tool: a calc cue AND a provision/interpretation reference
    if _CALC.search(q) and (qa.sections or qa.rules or "credit" in q.lower()):
        sigs.append("mixed_tool")
    return sigs


def complexity_score(qa) -> int:
    return len(complexity_signals(qa))


def is_complex(qa, threshold: int | None = None) -> bool:
    """True when the query has >= threshold complexity signals → escalate to the
    controller. `threshold=None` reads controller.complexity_threshold (default 2);
    an explicit value overrides the config (used by tests / callers that pin it)."""
    if threshold is None:
        try:
            from ..config import get_settings
            threshold = int(get_settings().p("controller", "complexity_threshold", default=2))
        except Exception:
            threshold = 2
    return complexity_score(qa) >= threshold


def tier(qa) -> str:
    """'complex' (→ controller) or 'simple' (→ fast single-pass)."""
    return "complex" if is_complex(qa) else "simple"

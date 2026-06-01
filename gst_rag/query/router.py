"""Route classifier: provision | rate | multi_hop | procedural.

Cheap rule-based first pass (fast, deterministic). Falls back to a small-LLM
classification only when rules are ambiguous (see pipeline). This is the core
v2 idea: GST is not one retrieval problem.
"""
from __future__ import annotations

import re
from enum import Enum

from .understanding import QueryAnalysis


class Route(str, Enum):
    rate = "rate"            # HSN / tax-rate lookup -> text-to-SQL
    multi_hop = "multi_hop"  # cross-referenced conditions -> graph traversal
    provision = "provision"  # interpretation -> hybrid RAG
    procedural = "procedural"  # how-to-file etc -> hybrid RAG (FAQ/circular biased)


_RATE_HINTS = re.compile(
    r"\b(rate|how much|percentage|percent|%|gst on|tax on|hsn|sac|slab)\b", re.I
)
_PROC_HINTS = re.compile(
    r"\b(how to|file|return|due date|deadline|register|registration|procedure|form\s*gstr)\b",
    re.I,
)


def route(qa: QueryAnalysis) -> Route:
    q = qa.raw.lower()
    # rate/HSN: explicit HSN code or rate language and no deep interpretation cue
    if qa.hsn_codes or (_RATE_HINTS.search(q) and "treatment" not in q):
        return Route.rate
    if qa.multi_hop:
        return Route.multi_hop
    if _PROC_HINTS.search(q):
        return Route.procedural
    return Route.provision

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
    computation = "computation"  # numeric calc (interest/late fee) -> deterministic engine
    chitchat = "chitchat"    # greeting / thanks / meta -> direct reply, no retrieval


_RATE_HINTS = re.compile(
    r"\b(rates?|how much|percentage|percent|%|gst on|tax on|hsn|sac|slabs?)\b", re.I
)
_PROC_HINTS = re.compile(
    r"\b(how to|file|return|due date|deadline|register|registration|procedure|form\s*gstr)\b",
    re.I,
)
# Relational cues: a query that asks how provisions connect needs the cross-ref graph
# even when it names only one provision explicitly ("how does §16 relate to ITC?").
_REL_CUE = re.compile(
    r"\b(relate[sd]?|relationship|read with|along with|together with|interaction|"
    r"interplay|interact[s]?|versus|vs\.?|difference between|compared? (?:to|with))\b",
    re.I,
)


def _distinct_provisions(qa: QueryAnalysis) -> set[str]:
    """Distinct provisions named, counted by BASE number so '16(2)' and '16(4)' are one
    (same section) but '16' and '17' are two. Sections/rules/notifications namespaced
    so section 42 and rule 42 don't merge."""
    def base(x: str) -> str:
        m = re.match(r"(\d+[A-Za-z]?)", x)
        return m.group(1).lower() if m else x.lower()

    keys = {f"s{base(s)}" for s in qa.sections}
    keys |= {f"r{base(r)}" for r in qa.rules}
    keys |= {f"n{n.lower()}" for n in qa.notifications}
    return keys


def is_multi_hop(qa: QueryAnalysis) -> bool:
    """Cross-provision when: the understanding heuristic already flagged it, OR the
    query names >=2 distinct provisions, OR it carries a relational cue. These are the
    questions the 565-provision graph exists to answer."""
    return bool(qa.multi_hop or len(_distinct_provisions(qa)) >= 2 or _REL_CUE.search(qa.raw))


def route(qa: QueryAnalysis) -> Route:
    # conversational / non-legal messages ("hello", "thanks", "who are you")
    # short-circuit before any legal routing — they need no corpus.
    from .chitchat import is_chitchat
    if is_chitchat(qa.raw):
        return Route.chitchat
    # numeric calc (interest u/s 50, late fee u/s 47) -> deterministic engine. Checked
    # before rate/provision: "interest on 1 lakh for 30 days" is a calculation, not a lookup.
    from ..compute.route import looks_computational
    if looks_computational(qa):
        return Route.computation
    q = qa.raw.lower()
    # rate/HSN: explicit HSN code or rate language and no deep interpretation cue
    if qa.hsn_codes or (_RATE_HINTS.search(q) and "treatment" not in q):
        return Route.rate
    if is_multi_hop(qa):
        return Route.multi_hop
    if _PROC_HINTS.search(q):
        return Route.procedural
    return Route.provision

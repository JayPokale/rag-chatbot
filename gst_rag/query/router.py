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


# FIX C: dropped bare "percentage|percent|%" (hit "pre-deposit percentage" etc.).
# "interest rate" is excluded in route() — it's a §50 provision, not an item rate.
_RATE_HINTS = re.compile(
    r"\b(rates?|how much|gst on|tax on|hsn|sac|slabs?)\b", re.I
)
# FIX B: require genuine procedural intent. Dropped bare nouns "register|registration|
# return|file" (they hijacked interpretation questions like "who must register under
# §24"). Kept how-to / procedure / due-date / form-GSTR signals.
_PROC_HINTS = re.compile(
    r"\b(how\s+to|how\s+do\s+(?:i|you)|procedure|process\s+for|due\s+date|deadline|"
    r"last\s+date|form\s*gstr|gstr[-\s]?\d)\b",
    re.I,
)
_INTEREST_RATE = re.compile(r"\binterest\s+rate\b", re.I)
# Cross-reference cues: a query that asks how provisions CONNECT needs the graph even
# when it names one provision ("how does §16 relate to ITC?"). Tightened: dropped
# "difference between" / "compared to" — those are usually single-section definitional
# ("difference between composite and mixed supply" is §8 alone), and concept-count now
# handles genuine two-topic comparisons.
_REL_CUE = re.compile(
    r"\b(relate[sd]?|relationship|read with|along with|together with|interaction|"
    r"interplay|interact[s]?|versus|vs\.?)\b",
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
    """Cross-provision when: the understanding heuristic flagged it, OR the query names
    >=2 distinct provisions, OR it carries an explicit cross-reference cue. (A pure
    concept-co-occurrence count was tried and reverted — single-provision questions
    naturally mention two concepts, e.g. "late fee for a return" = penalty+return, so
    it traded one error set for another. A real fix needs LLM-grade intent, not regex.)"""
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
    # FIX A: a query naming a specific section/rule is asking to INTERPRET that
    # provision — it must not be hijacked by a rate/procedural keyword. (Verified:
    # all correct rate+procedural golden items name no section.) An HSN code still
    # forces the rate lookup; 2+ provisions / cross-ref still route multi_hop below.
    named = bool(qa.sections or qa.rules)
    # rate/HSN: explicit HSN, or rate language (not "interest rate", not a named
    # provision, no "treatment" interpretation cue).
    rate_word = (_RATE_HINTS.search(q) and "treatment" not in q
                 and not _INTEREST_RATE.search(q))
    if qa.hsn_codes or (rate_word and not named):
        return Route.rate
    if is_multi_hop(qa):
        return Route.multi_hop
    if _PROC_HINTS.search(q) and not named:
        return Route.procedural
    return Route.provision


# Broad "explain the tax to me" questions ("what is GST?", "how does GST work?") have
# no statutory anchor — retrieval force-fits the charging/levy sections (§9) and the
# answer reads like trivia instead of an explanation. The pipeline sends these straight
# to the labelled general tier. Deliberately NARROW: only the umbrella tax terms;
# "what is input tax credit" stays on retrieval (it has a statutory definition).
_BROAD_CONCEPT = re.compile(
    r"^(?:what(?:'s|\s+is)|explain|define|describe|meaning\s+of|tell\s+me\s+about|how\s+does)\s+"
    r"(?:the\s+)?(?:india'?s\s+|indian\s+)?"
    r"(?:gst|goods\s+and\s+services?\s+tax|cgst|sgst|igst|utgst)"
    r"(?:\s+(?:tax|act|law|system|regime))?"
    r"(?:\s+works?)?"
    r"(?:\s+in\s+(?:simple|plain)\s+(?:terms|words|english))?"
    r"\s*\??\s*$",
    re.I,
)


def is_broad_conceptual(qa: QueryAnalysis) -> bool:
    """True for umbrella what-is/explain questions about GST itself (no named
    provision, no HSN) — the kind a conceptual overview answers better than statute
    chunks ever will."""
    if qa.sections or qa.rules or qa.hsn_codes:
        return False
    return bool(_BROAD_CONCEPT.match((qa.raw or "").strip()))

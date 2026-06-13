"""Amendment relation extraction (v2 amendment-graph foundation).

Detects amendment directives in notification / amendment-act text — "in section X,
for Y substitute Z", "rule 36 shall be omitted", "after clause (a) insert ..." — and
returns structured (action, target) relations. These become amends/supersedes edges
in the graph so POL can reason about supersession (which provision replaced which,
when). Deterministic regex, zero-LLM.

This module is the reusable core. Populating the LIVE graph happens at ingest and
needs a re-ingest; until then POL falls back to each provision's own validity window.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# a provision reference: "section 16", "rule 36", "clause (b)" (number or letter id)
_REF = re.compile(
    r"\b(section|sub-section|rule|sub-rule|clause|proviso)\s*\(?([0-9]+[A-Za-z]?|[a-z]{1,2})\)?",
    re.I,
)
# an amendment action verb
_ACTION = re.compile(
    r"\b(substitut\w+|omitted|omit|inserted|insert|amend\w*|re-?numbered)\b",
    re.I,
)


@dataclass(frozen=True)
class Amendment:
    action: str       # substitute | omit | insert | amend | renumber
    target: str       # normalised, e.g. "section 16", "rule 36"
    snippet: str = ""  # short context for audit


def _norm_action(word: str) -> str:
    w = word.lower()
    if w.startswith("substitut"):
        return "substitute"
    if w.startswith("omit"):
        return "omit"
    if w.startswith("insert"):
        return "insert"
    if w.startswith("re") and "number" in w:
        return "renumber"
    if w.startswith("amend"):
        return "amend"
    return w


def extract_amendments(text: str) -> list[Amendment]:
    """Structured amendment relations found in `text`. For each action verb, attach
    the nearest provision reference in the preceding ~90 chars. Deduplicated."""
    if not text:
        return []
    out: list[Amendment] = []
    seen: set[tuple[str, str]] = set()
    for am in _ACTION.finditer(text):
        # the provision being amended is named earlier in the SAME sentence as the
        # action verb (refs sit at the clause start, verbs at the end).
        sent_start = max(text.rfind(".", 0, am.start()),
                         text.rfind(";", 0, am.start())) + 1
        window = text[sent_start:am.start()]
        refs = list(_REF.finditer(window))
        if not refs:
            continue
        r = refs[-1]
        action = _norm_action(am.group(1))
        target = f"{r.group(1).lower()} {r.group(2).lower()}"
        key = (action, target)
        if key in seen:
            continue
        seen.add(key)
        snippet = text[max(0, am.start() - 50):am.end() + 25].strip()
        out.append(Amendment(action=action, target=target, snippet=snippet))
    return out


def amends_targets(text: str) -> set[str]:
    """Just the set of provision targets this text amends — convenient for graph
    edge creation ('this doc supersedes/amends these provisions')."""
    return {a.target for a in extract_amendments(text)}

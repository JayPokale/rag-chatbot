"""Escalation policy: when grounded retrieval (or rate lookup) can't answer, pick the next
tool. Order: official-domain web (only for fresh/fact queries, only when enabled) ->
general knowledge. Pure decision logic + a thin Answer builder; the heavy tools live
elsewhere and the general tier is injected to avoid a pipeline import cycle."""
from __future__ import annotations

import re
from typing import Callable, Optional

from ..schema import Answer
from .web import WebResult, search_official, web_enabled

# Cues that the query wants a CURRENT or SPECIFIC fact (latest amendment, a notification, a
# rate, a due date) — the kind an official-source lookup helps with. A conceptual "what is
# X" gets nothing from the web that general knowledge can't give, so it skips the web tier.
_FACT_CUE = re.compile(
    r"\b(latest|current|recent|new|today|this\s+year|amend(?:ed|ment|ments)?|"
    r"notification|circular|due\s+date|deadline|last\s+date|rate|fy|f\.y|"
    r"20\d{2})\b",
    re.I,
)

_WEB_BANNER = (
    "🌐 *From an official source* (not in our ingested document set — verify against the "
    "live page):\n\n"
)


def wants_fresh_facts(qa) -> bool:
    """True when the query seeks a current/specific fact the official web can supply."""
    return bool(_FACT_CUE.search(getattr(qa, "raw", "") or ""))


def _answer_from_web(query: str, qa, wr: WebResult, confidence: float) -> Answer:
    """Build a labelled, attributed Answer from an official-source fetch. The text is
    already allowlist-checked + injection-scanned by the web tool."""
    body = (wr.text or "").strip()[:1500]
    text = f"{_WEB_BANNER}{body}\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
    return Answer(
        query=query, route="web", text=text,
        confidence=max(confidence, 0.5), abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer="Fetched from an official GST source; verify against the live page.",
    )


def orchestrate_fallback(
    query: str, qa, route_name: str, confidence: float,
    *, general_fn: Callable[[str, object, str, float], Optional[Answer]],
) -> Optional[Answer]:
    """Escalate a failed grounded answer: official web (enabled + fact-seeking) -> general
    knowledge. Returns an Answer, or None when no tier can answer (caller then abstains).

    `general_fn` is the pipeline's existing general fallback, injected to avoid an import
    cycle. With the web tool off (the default), this is exactly `general_fn` — no behaviour
    change until the web tier is explicitly enabled AND a provider is registered."""
    if web_enabled() and wants_fresh_facts(qa):
        wr = search_official(query)
        if wr is not None:
            return _answer_from_web(query, qa, wr, confidence)
    return general_fn(query, qa, route_name, confidence)

"""Escalation policy: when grounded retrieval (or rate lookup) can't answer, pick the next
tool. Order: official-domain web (only for fresh/fact queries, only when enabled) ->
general knowledge. Pure decision logic + a thin Answer builder; the heavy tools live
elsewhere and the general tier is injected to avoid a pipeline import cycle."""
from __future__ import annotations

import re
from typing import Callable, Optional

from ..logging_utils import get_logger
from ..schema import Answer
from .web import WebResult, search_official, web_enabled

log = get_logger("orchestration.orchestrator")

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

# The web summariser saying "the source doesn't answer this" is a NON-answer: shipping it
# under the official-source banner (as happened for Rule 14A) reads like an answer while
# containing nothing. Detect it and fall through to the honest corpus-absence abstain.
_WEB_NO_ANSWER = re.compile(
    r"(?:source|text|page|document)[^.]{0,60}\bdoes\s+not\s+(?:actually\s+)?"
    r"(?:contain|answer|mention|address|provide|include|cover|specify)"
    r"|\bno\s+(?:information|mention|details?)\s+(?:about|on|regarding|of)\b"
    r"|\bnot\s+(?:found|present|available)\s+in\s+the\s+(?:source|text|page)",
    re.I,
)


def _names_provision(qa) -> bool:
    """True when the query cites a specific section/rule/form/notification. In the FALLBACK
    path (retrieval already failed to ground it), a named provision the corpus lacks — e.g.
    'Rule 14A' (a 2025 addition not in the index) — is a strong signal to check the official
    site, even without a recency cue word like 'latest'."""
    return bool(
        getattr(qa, "sections", None) or getattr(qa, "rules", None)
        or getattr(qa, "notifications", None)
    )


def wants_fresh_facts(qa) -> bool:
    """True when the query seeks a current/specific fact the official web can supply: an
    explicit recency cue, OR a named provision that grounded retrieval couldn't answer."""
    return bool(_FACT_CUE.search(getattr(qa, "raw", "") or "")) or _names_provision(qa)


def should_try_web(qa) -> bool:
    """Whether to consult the official-domain web tier on a corpus MISS.

    Broadened 2026-07-05 (owner: use internet search to catch wrong answers): we reach
    this only AFTER grounded retrieval already failed, so an official-source lookup beats
    the model's memory for ANY substantive GST question — not just recency/named-provision
    ones. The earlier fact-cue-only gate let conceptual questions ('is GST applicable on
    free samples?') skip the web and answer wrongly from memory. Now the web tier fires for
    any query with real content; only trivially short/empty queries skip it."""
    q = (getattr(qa, "raw", "") or "").strip()
    return len(q.split()) >= 2


def _is_stub(text: str) -> bool:
    return text.lstrip().startswith("[STUB ANSWER")


def _answer_from_web(query: str, qa, wr: WebResult, confidence: float) -> Optional[Answer]:
    """Build a labelled, attributed Answer from an official-source fetch. The page text is
    already allowlist-checked + injection-scanned by the web tool; here we LLM-summarise it
    into a tight answer (the raw page is noisy), falling back to the raw snippet when no
    live LLM is configured. Returns None when the fetched page does NOT actually answer
    the question — the caller then abstains honestly instead of shipping a banner-wrapped
    non-answer."""
    question = getattr(qa, "raw", None) or query
    raw = (wr.text or "").strip()
    body = raw
    try:
        from ..llm.generate import web_summarize

        summary = web_summarize(question, raw, wr.url)
        if summary and not _is_stub(summary):
            body = summary.strip()
        else:
            body = raw[:1500]                       # no live LLM -> show the raw snippet
    except Exception as e:                          # summariser must never break the answer
        log.warning("web summarise failed (%s); using raw snippet", e)
        body = raw[:1500]
    if _WEB_NO_ANSWER.search(body):
        log.info("web tier fetched %s but it doesn't answer the question; skipping", wr.url)
        return None
    text = f"{_WEB_BANNER}{body}\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
    return Answer(
        query=query, route="web", text=text,
        confidence=max(confidence, 0.5), abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer="Fetched from an official GST source; verify against the live page.",
    )


def orchestrate_fallback(
    query: str, qa, route_name: str, confidence: float,
    *, general_fn: Callable[..., Optional[Answer]], hits=None,
) -> Optional[Answer]:
    """Escalate a failed grounded answer: official web (enabled + fact-seeking) -> general
    knowledge. Returns an Answer, or None when no tier can answer (caller then abstains).

    `general_fn` is the pipeline's existing general fallback, injected to avoid an import
    cycle. `hits` (1.1) are the low-confidence retrieved chunks, forwarded so the general
    tier can answer open-book instead of purely from memory. With the web tool off (the
    default), this is exactly `general_fn` — no behaviour change until the web tier is
    explicitly enabled AND a provider is registered."""
    if web_enabled() and should_try_web(qa):
        wr = search_official(query)
        if wr is not None:
            ans = _answer_from_web(query, qa, wr, confidence)
            if ans is not None:                     # page didn't answer -> next tier
                return ans
    return general_fn(query, qa, route_name, confidence, hits=hits)

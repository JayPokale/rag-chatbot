"""Escalation policy: when grounded retrieval (or rate lookup) can't answer, pick the next
tool. Order: official-domain web (only for fresh/fact queries, only when enabled) ->
general knowledge. Pure decision logic + a thin Answer builder; the heavy tools live
elsewhere and the general tier is injected to avoid a pipeline import cycle."""
from __future__ import annotations

import re
from typing import Callable, Optional

from ..logging_utils import get_logger
from ..schema import Answer
from .web import (
    WebResult,
    internet_fallback_enabled,
    search_internet,
    search_official,
    web_enabled,
)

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

# Labelling policy (owner): NO banner text inside the answer body. The route
# ("web" / "internet") and the disclaimer field are the labelling — the UI renders a
# badge from them. The body reads like a normal answer; only the source line is kept
# (it is the citation for a fetched page).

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


def _summarise(query: str, qa, wr: WebResult) -> Optional[str]:
    """LLM-summarise a fetched page into a tight answer (the raw page is noisy). Returns
    None when the page does NOT answer the question, OR when no live summariser is
    available — the caller then tries the next tier. We used to fall back to the raw
    page snippet here, but a fetched page is nav-bars + boilerplate with the answer
    buried somewhere in 1500 chars: users got page vomit instead of an answer
    (2026-07-07). Skipping the tier lets the general tier give a clean short answer,
    and a fully stubbed deployment abstains honestly."""
    question = getattr(qa, "raw", None) or query
    raw = (wr.text or "").strip()
    try:
        from ..llm.generate import web_summarize

        summary = web_summarize(question, raw, wr.url)
    except Exception as e:                          # summariser must never break the answer
        log.warning("web summarise failed (%s); skipping web tier", e)
        return None
    if not summary or _is_stub(summary):
        log.warning("web summariser returned stub (no live LLM?); skipping web tier for %s",
                    wr.url)
        return None
    body = summary.strip()
    if _WEB_NO_ANSWER.search(body):
        log.info("web tier fetched %s but it doesn't answer the question; skipping", wr.url)
        return None
    return body


def _answer_from_web(query: str, qa, wr: WebResult, confidence: float) -> Optional[Answer]:
    """Labelled, attributed Answer from an OFFICIAL-source fetch (allowlist-checked +
    injection-scanned by the web tool). None when the page doesn't answer the question."""
    body = _summarise(query, qa, wr)
    if body is None:
        return None
    text = f"{body}\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
    return Answer(
        query=query, route="web", text=text,
        confidence=max(confidence, 0.5), abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer="Fetched from an official GST source; verify against the live page.",
    )


def _answer_from_internet(query: str, qa, wr: WebResult, confidence: float) -> Optional[Answer]:
    """Labelled Answer from an OPEN-WEB fetch (Tier-2.5). Same summarise + no-answer guard
    as the official tier, but the route, banner and disclaimer all say 'internet /
    unofficial' — the user must be able to tell this apart from grounded or official
    answers at a glance. Confidence is floored lower than the official tier's."""
    body = _summarise(query, qa, wr)
    if body is None:
        return None
    text = f"{body}\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
    return Answer(
        query=query, route="internet", text=text,
        confidence=max(confidence, 0.35), abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer="Found via an open internet search of unofficial sources. Treat it as "
                   "a pointer, not authority — verify against CBIC / the GST portal.",
    )


def gather_web(query: str, qa) -> tuple[Optional[WebResult], Optional[str]]:
    """Fetch the best available web page WITHOUT summarising it — the blended-fallback
    path feeds the raw page into ONE combined generation instead of burning an LLM call
    per tier. Same enable flags, official-first order and wall-clock budget as the tier
    chain. Returns (result, tier) where tier is "web" (official) or "internet" (open
    web); (None, None) when nothing was fetched."""
    import time

    from ..config import get_settings

    if not should_try_web(qa):
        return None, None
    budget = float(get_settings().p("orchestration", "web_budget_s", default=20.0))
    t0 = time.monotonic()
    if web_enabled():
        wr = search_official(query)
        if wr is not None and (wr.text or "").strip():
            return wr, "web"
    if internet_fallback_enabled():
        if time.monotonic() - t0 < budget:
            wr = search_internet(query)
            if wr is not None and (wr.text or "").strip():
                return wr, "internet"
        else:
            log.info("web budget (%.0fs) spent on the official tier; skipping internet tier",
                     budget)
    return None, None


def orchestrate_fallback(
    query: str, qa, route_name: str, confidence: float,
    *, general_fn: Callable[..., Optional[Answer]], hits=None,
) -> Optional[Answer]:
    """Escalate a failed grounded answer: official web -> open internet -> general
    knowledge. Returns an Answer, or None when no tier can answer (caller then abstains).

    The internet tier (2.5) exists because the official allowlist is narrow: when neither
    the corpus nor the five official portals have the answer, an open-web page — clearly
    labelled as unofficial — still beats the model answering from memory. `general_fn` is
    the pipeline's existing general fallback, injected to avoid an import cycle. `hits`
    (1.1) are the low-confidence retrieved chunks, forwarded so the general tier can
    answer open-book instead of purely from memory. With both web tools off (the code
    default), this is exactly `general_fn`.

    The web tiers share a WALL-CLOCK BUDGET (`orchestration.web_budget_s`): on hosts
    where the search engine is slow/blocked (datacenter IPs), stacked timeouts once
    added a silent minute+ before the general tier — the tunnel canceled the request
    first. When the official tier exhausts the budget, the internet tier is skipped."""
    import time

    from ..config import get_settings

    budget = float(get_settings().p("orchestration", "web_budget_s", default=20.0))
    t0 = time.monotonic()
    if should_try_web(qa):
        if web_enabled():
            wr = search_official(query)
            if wr is not None:
                ans = _answer_from_web(query, qa, wr, confidence)
                if ans is not None:                 # page didn't answer -> next tier
                    return ans
        if internet_fallback_enabled():
            if time.monotonic() - t0 < budget:
                wr = search_internet(query)
                if wr is not None:
                    ans = _answer_from_internet(query, qa, wr, confidence)
                    if ans is not None:
                        return ans
            else:
                log.info("web budget (%.0fs) spent on the official tier; skipping internet tier", budget)
    return general_fn(query, qa, route_name, confidence, hits=hits)

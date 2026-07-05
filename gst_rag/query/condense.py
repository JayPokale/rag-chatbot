"""History-aware query condensation for multi-turn chat.

A follow-up like "what about for trucks?" or "and the conditions?" is meaningless
to the retriever in isolation. Given the recent turns, rewrite the follow-up into
a STANDALONE question; the rest of the stateless pipeline (route -> retrieve ->
generate) then works unchanged and the cache key reflects the resolved question.

One small-model LLM call, and ONLY when history is present — the first turn of a
chat pays zero overhead. Falls back to the raw query when the LLM is down (stub)
or the rewrite looks degenerate, so a throttled tier never breaks follow-ups
(they just lose the context rewrite).
"""
from __future__ import annotations

import re
from typing import Optional

from ..llm.client import get_llm
from ..logging_utils import get_logger
from .chitchat import looks_conversational

log = get_logger("condense")

# Keep the rewrite cheap and bounded: only the last few turns matter for resolving
# pronouns / elisions, and a long transcript blows the free-tier token budget.
_MAX_TURNS = 6
_MAX_CHARS = 1500

_SYSTEM = (
    "You rewrite a user's follow-up message into a standalone question for a GST "
    "(India) legal search engine. Use the chat history ONLY to resolve references "
    "(pronouns, 'it', 'that', 'what about X', elided subjects). Do NOT answer. Do "
    "NOT add facts or law not present in the messages. If the follow-up is already "
    "self-contained, return it unchanged. Output ONLY the rewritten question, one line."
)


def _is_stub(text: str) -> bool:
    return text.lstrip().startswith("[STUB ANSWER")


def _format_history(history: list[dict]) -> str:
    lines: list[str] = []
    for turn in history[-_MAX_TURNS:]:
        role = (turn.get("role") or "").strip().lower()
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        who = "User" if role in ("user", "human") else "Assistant"
        # answers can be long; the rewrite only needs the gist for reference resolution
        lines.append(f"{who}: {content[:400]}")
    return "\n".join(lines)


# Reference / elision cues that mean the message leans on prior turns.
_ELISION = re.compile(
    r"^\s*(and|also|but|or|then|so|what about|how about|what if|ok|okay)\b", re.I)
_REFERENCE = re.compile(
    r"\b(it|its|it'?s|that|this|those|these|they|them|their|there|the same|"
    r"above|previous|earlier|former|latter|he|she|him|her|his)\b", re.I)


# A self-contained legal question — names its own section/rule/form/topic — should NEVER
# be rewritten against history just because it contains a stray "it"/"the". That false
# trigger rewrote a full credit-note question into the PRIOR question and served the wrong
# answer (2026-07-06). Presence of any of these = the question stands on its own.
_SELF_CONTAINED = re.compile(
    r"\b(section|sec\.?|rule|form|gstr|schedule|notification|circular|chapter|"
    r"under which|what is|explain|define|conditions?|time limit|due date|eligibility|"
    r"credit note|debit note|input tax credit|e-?way bill|composition|registration)\b",
    re.I)


def _needs_context(query: str) -> bool:
    """Decide if THIS message needs prior turns to be understood. Self-contained
    questions and social messages do not (skip the rewrite + its LLM call); only a
    terse fragment or a message that OPENS with an elision cue does. Deterministic, no LLM.

    Conservative on purpose: a wrong rewrite silently answers a DIFFERENT question, which
    is far worse than missing a context rewrite. So a long question that merely contains a
    pronoun is treated as self-contained — a mid-sentence 'it' is not enough to rewrite."""
    q = (query or "").strip()
    if not q:
        return False
    if looks_conversational(q):      # "Hello", "thanks", "ok" — never rewrite
        return False
    words = q.split()
    # a clearly self-contained legal question never needs history, even with a stray pronoun
    if _SELF_CONTAINED.search(q) and len(words) >= 6:
        return False
    if _ELISION.search(q):           # OPENS with "and/also/what about…" -> a follow-up
        return True
    if len(words) <= 4:              # terse fragment likely elides ("for trucks?")
        return True
    # a short-ish question leaning on a pronoun (and not self-contained) may be a follow-up
    if len(words) <= 12 and _REFERENCE.search(q):
        return True
    return False


def condense(query: str, history: Optional[list[dict]]) -> str:
    """Rewrite `query` into a standalone question using `history`.

    `history` is the prior turns as `{"role": "user"|"assistant", "content": str}`,
    OLDEST first, NOT including the current `query`. Returns the original query
    unchanged when there is no history, the message is self-contained, or the
    rewrite fails.
    """
    if not history:
        return query
    if not _needs_context(query):    # self-contained / social — use NO prior context
        return query
    hist = _format_history(history)
    if not hist:
        return query

    prompt = (
        f"CHAT HISTORY:\n{hist}\n\nFOLLOW-UP: {query}\n\n"
        "Standalone question:"
    )[:_MAX_CHARS + len(query)]

    try:
        out = get_llm().complete(
            prompt, system=_SYSTEM, model="small", temperature=0.0, max_tokens=120
        ).strip()
    except Exception as e:  # never let condensation break the turn
        log.warning("condense failed (%s); using raw query", e)
        return query

    if not out or _is_stub(out):
        return query
    # strip a leading label the small model sometimes echoes
    for prefix in ("Standalone question:", "Question:", "Rewritten:"):
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix):].strip()
    # guard against a degenerate rewrite (model refused / returned the whole history)
    if len(out) > 400 or not out:
        return query
    # Anti-hijack guard: a valid rewrite RESOLVES references in the follow-up, so it keeps
    # most of the follow-up's own content words. If the rewrite shares almost nothing with
    # the original (the model answered the PRIOR question instead), distrust it and keep the
    # raw query — this is what stopped a credit-note question becoming a time-of-supply one.
    def _content_words(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}
    ow, rw = _content_words(query), _content_words(out)
    if ow and len(ow & rw) / len(ow) < 0.4:
        log.warning("condense rewrite shares <40%% of the query's words (%r -> %r); "
                    "keeping raw query", query, out)
        return query
    if out != query:
        log.info("condensed follow-up: %r -> %r", query, out)
    return out

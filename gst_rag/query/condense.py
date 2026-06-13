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


def _needs_context(query: str) -> bool:
    """Decide if THIS message needs prior turns to be understood. Self-contained
    questions and social messages do not (skip the rewrite + its LLM call);
    pronoun/elision follow-ups and terse fragments do. Deterministic, no LLM."""
    q = (query or "").strip()
    if not q:
        return False
    if looks_conversational(q):      # "Hello", "thanks", "ok" — never rewrite
        return False
    if _ELISION.search(q) or _REFERENCE.search(q):
        return True
    if len(q.split()) <= 4:          # terse follow-up likely elides ("for trucks?")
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
    if out != query:
        log.info("condensed follow-up: %r -> %r", query, out)
    return out

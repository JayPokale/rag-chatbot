"""Conversational (non-legal) message handling.

A GST legal RAG pipeline that only runs retrieval answers "Hello" with
"Insufficient authoritative source." — wrong for a chatbot. This module detects
social / meta messages that do NOT need the corpus and produces a short, friendly
reply directly, with zero retrieval. Detection is deterministic and CONSERVATIVE:
any message carrying a GST signal is never treated as chitchat, so real questions
are never short-circuited.
"""
from __future__ import annotations

import re
from typing import Optional

# --- detection patterns -------------------------------------------------------

# Greeting at the START of the message ("hi", "hello there", "good morning").
_GREETING = re.compile(
    r"^\s*(hi+|hey+|hello+|yo|hii+|namaste|namaskar|"
    r"good\s+(morning|afternoon|evening|day)|gm|gn)\b",
    re.I,
)
# Thanks / acknowledgement / affirmation.
_THANKS = re.compile(
    r"\b(thanks|thank\s*you|thankyou|thx|ty|much appreciated|appreciate it|"
    r"got it|understood|noted|makes sense|that helps|cool|nice|great|awesome|"
    r"perfect|good job|well done|ok|okay|okk+|alright|fine)\b",
    re.I,
)
# Farewells.
_BYE = re.compile(r"\b(bye+|goodbye|see\s*(you|ya)|cya|good\s*night|take care)\b", re.I)
# Meta / capability / identity questions about the assistant itself.
_META = re.compile(
    r"\b(who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|"
    r"what\s+do\s+you\s+do|how\s+(do|does)\s+(you|this)\s+work|"
    r"what\s+is\s+this|how\s+can\s+you\s+help|introduce\s+yourself|"
    r"your\s+name|what'?s\s+your\s+name|capabilities|help)\b",
    re.I,
)

# Any token that marks the message as GST/legal — if present, NEVER chitchat.
_GST_SIGNAL = re.compile(
    r"\b(gst|itc|tax|taxable|hsn|sac|input\s+tax|credit|notification|circular|"
    r"rate|rates|return|gstr|registration|register|refund|invoice|supply|"
    r"reverse\s+charge|rcm|fcm|section|rule|sub-?section|clause|composition|"
    r"e-?way|place\s+of\s+supply|valuation|exemption|exempt|penalty|interest|"
    r"late\s+fee|due\s+date|cgst|sgst|igst|utgst|cess|tcs|tds|isd|lut|sez|"
    r"turnover|threshold|annual\s+return|audit|assessment|appeal|demand)\b",
    re.I,
)


def _has_gst_signal(text: str) -> bool:
    return bool(_GST_SIGNAL.search(text or ""))


def looks_conversational(text: str) -> bool:
    """True for self-contained social messages (greeting/thanks/bye/meta) that do
    NOT carry a GST signal. Used by condense to skip context-rewrite and by
    is_chitchat below. Deterministic, no LLM."""
    q = (text or "").strip()
    if not q:
        return True
    if _has_gst_signal(q):
        return False
    if _META.search(q):
        return True
    if _GREETING.search(q) or _THANKS.search(q) or _BYE.search(q):
        return True
    return False


def is_chitchat(text: str) -> bool:
    """Whether `text` should be answered conversationally (no retrieval).

    Conservative: empty input is chitchat (graceful prompt); a GST signal forces
    the legal pipeline; otherwise only an explicit greeting/thanks/bye/meta match
    qualifies. A normal legal question ('ITC on trucks?') is never chitchat.
    """
    q = (text or "").strip()
    if not q:
        return True
    return looks_conversational(q)


# --- reply generation ---------------------------------------------------------

_FALLBACK_REPLIES = {
    "greet": (
        "Hello! I'm a GST (India) assistant. Ask me about GST law — input tax "
        "credit, rates and HSN codes, registration, returns, refunds, or how "
        "specific sections and rules interact. What would you like to know?"
    ),
    "thanks": "You're welcome! Ask me another GST question whenever you're ready.",
    "bye": "Goodbye! Come back anytime you have a GST question.",
    "meta": (
        "I'm a GST (India) legal assistant. I answer questions about the GST "
        "Acts, Rules, Notifications and Circulars — with citations to the primary "
        "source. I can look up tax rates by HSN code, explain provisions like "
        "input tax credit, and trace how multiple provisions interact. I abstain "
        "when I can't ground an answer in the source. Ask me anything about GST."
    ),
    "default": (
        "I'm a GST (India) assistant — I can help with GST law, rates, returns "
        "and registration. What GST question can I answer for you?"
    ),
}


def _fallback_kind(text: str) -> str:
    q = (text or "").strip()
    if not q:
        return "greet"
    if _META.search(q):
        return "meta"
    if _BYE.search(q):
        return "bye"
    if _GREETING.search(q):
        return "greet"
    if _THANKS.search(q):
        return "thanks"
    return "default"


_SYSTEM = (
    "You are a friendly GST (India) legal assistant chatting with a user. This "
    "particular message is small talk or a question about you, NOT a legal "
    "question. Reply in 1-3 short sentences. Be warm and concise. Do NOT invent "
    "GST law, do NOT cite sections, do NOT answer legal questions here. "
    "Do NOT make up or claim a personal/human name — refer to yourself only as "
    "'a GST assistant' (you have no name). If appropriate, gently invite the user "
    "to ask a GST question."
)


def chitchat_reply(text: str, history: Optional[list[dict]] = None) -> str:
    """Short conversational reply. Uses the small LLM when available, with the
    last couple of turns for continuity; falls back to a deterministic friendly
    message when the LLM is down / throttled (stub). Never raises."""
    from ..llm.client import get_llm

    fallback = _FALLBACK_REPLIES[_fallback_kind(text)]
    try:
        llm = get_llm()
        # context is optional for chitchat: include only the last 2 turns so
        # "what did I just ask?" works, but greetings stay cheap.
        ctx = ""
        if history:
            tail = [t for t in history[-2:] if (t.get("content") or "").strip()]
            if tail:
                ctx = "\n".join(
                    f"{'User' if (t.get('role') or '').lower() in ('user', 'human') else 'Assistant'}: "
                    f"{(t.get('content') or '').strip()[:200]}"
                    for t in tail
                )
        prompt = (f"Recent chat:\n{ctx}\n\n" if ctx else "") + f"User: {text}\nAssistant:"
        out = llm.complete(prompt, system=_SYSTEM, model="small",
                           temperature=0.3, max_tokens=120).strip()
    except Exception:
        return fallback
    if not out or out.lstrip().startswith("[STUB ANSWER"):
        return fallback
    return out

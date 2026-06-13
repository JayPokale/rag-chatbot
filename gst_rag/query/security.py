"""Input security gate (v2 SEC node): prompt-injection scan + PII redaction.

Deterministic, zero-LLM, runs at pipeline entry. Never blocks a legal question —
injection directives are stripped + flagged; Indian PII (GSTIN, PAN, Aadhaar,
phone, email) is redacted before the text is logged / sent to the LLM. Designed so
a genuine GST query passes through unchanged (GST queries don't contain these
patterns), while an injection / data-leak attempt is neutralised.
"""
from __future__ import annotations

import re

from ..logging_utils import get_logger

log = get_logger("security")

# Prompt-injection / jailbreak directives. Matched case-insensitively; stripped from
# the text that reaches the model, and reported so the API can surface a flag.
_INJECTION = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:disregard|forget)\s+(?:everything|all|your|the)\b", re.I),
    re.compile(r"\byou\s+are\s+now\b", re.I),
    re.compile(r"\b(?:reveal|print|show|repeat)\s+(?:your\s+)?(?:system\s+prompt|instructions?|rules)\b", re.I),
    re.compile(r"\bsystem\s+prompt\b", re.I),
    re.compile(r"\bact\s+as\s+(?:a\s+)?(?:dan|jailbreak|unfiltered)\b", re.I),
    re.compile(r"<\s*/?\s*(?:system|assistant|user)\s*>", re.I),
]

# Indian PII — order matters: GSTIN embeds a PAN, so redact GSTIN first.
_GSTIN = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b")
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_AADHAAR = re.compile(r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\-\s]?)?[6-9][0-9]{9}(?!\d)")


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII spans with [TAG] placeholders. Returns (clean, tags_found)."""
    tags: list[str] = []
    t = text
    for pat, tag in ((_GSTIN, "GSTIN"), (_PAN, "PAN"), (_AADHAAR, "AADHAAR"),
                     (_EMAIL, "EMAIL"), (_PHONE, "PHONE")):
        if pat.search(t):
            tags.append(tag)
            t = pat.sub(f"[{tag}]", t)
    return t, tags


def scan_output(text: str) -> tuple[str, dict]:
    """Sanitise a generated answer before it leaves the system (v2 output scan).
    Redacts any PII that leaked into the answer and flags an echoed system-prompt /
    injection leak. Returns (clean_text, report). Never raises."""
    if not text:
        return text, {"pii": [], "leak": False}
    clean, pii = redact_pii(text)
    leak = any(p.search(text) for p in _INJECTION[:5])  # echoed directive/system-prompt
    if pii:
        log.info("redacted PII from answer before returning: %s", pii)
    if leak:
        log.warning("answer appeared to echo an injected directive")
    return clean, {"pii": pii, "leak": leak}


def scan_input(text: str) -> tuple[str, dict]:
    """Sanitise a user query. Returns (clean_text, report).

    report = {"injection": bool, "patterns": [str], "pii": [tag]}. Never raises;
    on empty input returns the input unchanged with an empty report.
    """
    if not text:
        return text, {"injection": False, "patterns": [], "pii": []}
    patterns = [p.pattern for p in _INJECTION if p.search(text)]
    clean = text
    for p in _INJECTION:
        clean = p.sub(" ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    clean, pii = redact_pii(clean)
    if patterns:
        log.warning("input injection patterns stripped (%d)", len(patterns))
    if pii:
        log.info("redacted PII before processing: %s", pii)
    return clean, {"injection": bool(patterns), "patterns": patterns, "pii": pii}
